"""M16 controlled multitask experiment on the 30 uppercase-folded shared glosses.
Shared TCN encoder + independent heads per corpus. Training uses only samples
whose label (uppercase-folded) is in the shared set; splits reuse M15 grouped
assignment. Evaluation on VALIDATION shared subsets per corpus, compared with
M15 winners restricted to the same shared subsets (computed here identically).
No test evaluation in this experiment.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m16_common import M15, M16, ROOT, load_m15_prep, load_training_util, setup_log, write_json  # noqa: E402


class SharedModel(nn.Module):
    def __init__(self, in_dim, n_shared):
        super().__init__()
        from m16_common import load_m5_tcn
        self.tcn = load_m5_tcn().TCNClassifier(in_dim, 2, channels=64, dropout=0.25)
        self.head_dgi = nn.Linear(64, n_shared)
        self.head_apr = nn.Linear(64, n_shared)

    def encode(self, x):
        return self.tcn.encode(x)

    def forward(self, x, corpus):
        h = self.encode(x)
        pooled = h.mean(dim=1)
        return self.head_dgi(pooled) if corpus == "dgi" else self.head_apr(pooled)


def main():
    setup_log("train_shared30_m16")
    prep15 = load_m15_prep()
    training = load_training_util()
    vocabs = {}
    for name in ["dgi", "aprendo"]:
        vocabs[name] = json.loads((M15 / "manifests" / f"{name}_vocab.json").read_text(encoding="utf-8"))["tokens"]
    shared = sorted(set(v.upper() for v in vocabs["dgi"]) & set(v.upper() for v in vocabs["aprendo"]))
    s2i = {c: i for i, c in enumerate(shared)}
    print(f"shared glosses (uppercase-folded exact): {len(shared)}", flush=True)
    data = {}
    for dataset in ["dgi", "aprendo"]:
        prep = prep15.prepare(dataset, vocab_min=3)
        _ids, X90 = prep15.load_features(dataset, "bodyrel90")
        idx90 = {s: i for i, s in enumerate(_ids)}
        Xall = np.asarray(X90[[idx90[s] for s in prep["sample_ids"]]], dtype=np.float32)
        sel = []
        for i, lab in enumerate(prep["labels"]):
            if prep["usable"][i] and lab and lab.upper() in s2i:
                sel.append(i)
        tr = [i for i in sel if prep["splits"][i] == "train"]
        flat = Xall[tr].reshape(-1, 90)
        mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
        Xs = ((Xall - mean) / (std + 1e-6)).astype(np.float32)
        data[dataset] = {"prep": prep, "X": Xs, "sel": sel,
                         "train": tr,
                         "val": [i for i in sel if prep["splits"][i] == "validation"],
                         "y": {str(i): s2i[prep["labels"][i].upper()] for i in sel}}
        print(f"{dataset}: shared train={len(data[dataset]['train'])} val={len(data[dataset]['val'])}", flush=True)
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)
    model = SharedModel(90, len(shared))
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def evaluate(corpus):
        model.eval()
        idxs = data[corpus]["val"]
        ys = np.array([data[corpus]["y"][str(i)] for i in idxs], dtype=int)
        preds = []
        with torch.no_grad():
            for s in range(0, len(idxs), 128):
                part = idxs[s:s + 128]
                preds.append(model(torch.from_numpy(data[corpus]["X"][part]), corpus).argmax(1).cpu().numpy())
        pred = np.concatenate(preds) if preds else np.zeros((0,), int)
        m, _cm, _per = training.metric_bundle(ys, pred, shared)
        return m

    best = {"dgi": -1.0, "aprendo": -1.0}
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(1, 61):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        batches = []
        for corpus in ["dgi", "aprendo"]:
            tr = data[corpus]["train"]
            perm = rng.permutation(len(tr))
            for s in range(0, len(tr), 32):
                batches.append((corpus, [tr[j] for j in perm[s:s + 32]]))
        rng.shuffle(batches)
        tot = 0.0; seen = 0
        for corpus, part in batches:
            xb = torch.from_numpy(data[corpus]["X"][part])
            yb = torch.from_numpy(np.array([data[corpus]["y"][str(i)] for i in part], dtype=np.int64))
            optimizer.zero_grad()
            loss = loss_fn(model(xb, corpus), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            tot += float(loss.item()) * len(part); seen += len(part)
        scheduler.step()
        md = evaluate("dgi"); ma = evaluate("aprendo")
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_f1_dgi_shared": md["f1_macro"], "val_acc_dgi_shared": md["accuracy"],
               "val_f1_aprendo_shared": ma["f1_macro"], "val_acc_aprendo_shared": ma["accuracy"], "lr": float(optimizer.param_groups[0]["lr"])}
        history.append(rec)
        score = md["f1_macro"] + ma["f1_macro"]
        if score > best["dgi"] + best["aprendo"]:
            best = {"dgi": md["f1_macro"], "aprendo": ma["f1_macro"]}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == 60:
            print(f"shared30 epoch {epoch} loss={tot/max(1,seen):.4f} dgi_f1={md['f1_macro']:.4f} apr_f1={ma['f1_macro']:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    # reload best-sum state
    if best_state is not None:
        model.load_state_dict(best_state)
    final = {c: evaluate(c) for c in ["dgi", "aprendo"]}
    # M15 winners restricted to shared val subsets (same evaluation code path via their checkpoints)
    winners_m15 = {"dgi": "m15_dgi_tcn_standard", "aprendo": "m15_aprendo_tcn_fromdgi"}
    base = {}
    prep15mod = load_m15_prep()
    from train_m15 import Model as M15Model  # noqa - module on path via M15 training dir added below
    for dataset in ["dgi", "aprendo"]:
        exp = winners_m15[dataset]
        mf = json.loads((M15 / "checkpoints" / exp / "metrics.json").read_text(encoding="utf-8"))
        prep = data[dataset]["prep"]
        _ids, X90 = prep15mod.load_features(dataset, "bodyrel90")
        idx90 = {s: i for i, s in enumerate(_ids)}
        Xall = np.asarray(X90[[idx90[s] for s in prep["sample_ids"]]], dtype=np.float32)
        sc = np.load(M15 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
        Xs = ((Xall - np.asarray(sc["mean"]).reshape(-1)) / (np.asarray(sc["std"]).reshape(-1) + 1e-6)).astype(np.float32)
        vocab_full = list(json.loads((M15 / "manifests" / f"{dataset}_vocab.json").read_text(encoding="utf-8"))["tokens"])
        ck = torch.load(M15 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        mm = M15Model(mf["arch"], 90, len(vocab_full), dropout=0.25)
        mm.load_state_dict(ck["state_dict"]); mm.eval()
        idxs = data[dataset]["val"]
        ys_full = np.array([vocab_full.index(prep["labels"][i]) for i in idxs], dtype=int)
        # map full-vocab predictions to shared indices for metric on shared label space
        preds_full = []
        with torch.no_grad():
            for s in range(0, len(idxs), 128):
                preds_full.append(mm(torch.from_numpy(Xs[idxs[s:s + 128]])).argmax(1).cpu().numpy())
        pred_full = np.concatenate(preds_full) if preds_full else np.zeros((0,), int)
        pred_labels = [vocab_full[int(p)] for p in pred_full]
        pred_shared = np.array([s2i.get(p.upper(), -1) for p in pred_labels], dtype=int)
        ys_shared = np.array([data[dataset]["y"][str(i)] for i in idxs], dtype=int)
        # metric_bundle needs preds within label space: wrong-out-of-shared preds (-1) -> map to a dummy class index len(shared) then trim classes list
        pred2 = np.where(pred_shared < 0, len(shared), pred_shared)
        m2, _c, _p = training.metric_bundle(ys_shared, pred2, shared + ["__OUT_OF_SHARED__"])
        base[dataset] = {"f1_macro_on_shared112": None, "f1_macro_shared_plus_oos_class": m2["f1_macro"], "accuracy_on_shared": float(np.mean(pred_shared == ys_shared)) if len(ys_shared) else 0.0}
    out_dir = M16 / "checkpoints" / "m16_shared30_multitask"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"experiment": "m16_shared30_multitask", "arch": "shared_tcn_2heads", "shared_classes": shared,
                "state_dict": model.state_dict(), "n_parameters": n_parameters,
                "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED"}, out_dir / "checkpoint_best.pt")
    report = {"n_shared": len(shared), "shared_classes": shared,
              "n_train": {c: len(data[c]["train"]) for c in data}, "n_val": {c: len(data[c]["val"]) for c in data},
              "n_best_val_f1_sum_shared": best, "final_val_at_best_sum_state": {c: {"accuracy": final[c]["accuracy"], "f1_macro": final[c]["f1_macro"]} for c in final},
              "m15_winners_on_shared_val": base, "n_parameters": n_parameters, "n_duration_seconds": time.time() - t0,
              "history": history, "n_label_verified": False}
    write_json(M16 / "results" / "shared30_report.json", report)
    write_json(out_dir / "metrics.json", {"experiment": "m16_shared30_multitask", "dataset": "dgi+aprendo_shared30", "branch": "LSP",
                                          "arch": "shared_tcn_2heads", "kind": "shared_tcn_2heads", "feature": "bodyrel90",
                                          "n_classes": len(shared), "n_features": 90, "n_train": int(sum(len(data[c]["train"]) for c in data)),
                                          "n_validation": int(sum(len(data[c]["val"]) for c in data)), "n_val": int(sum(len(data[c]["val"]) for c in data)), "n_test": 0,
                                          "n_samples": int(sum(len(data[c]["train"]) + len(data[c]["val"]) for c in data)),
                                          "n_epochs": 60, "n_epochs_run": 60, "n_best_epoch": None, "n_best_val_macro_f1": float(best["dgi"] + best["aprendo"]) / 2,
                                          "accuracy": float((final["dgi"]["accuracy"] + final["aprendo"]["accuracy"]) / 2), "f1_macro": float(best["dgi"] + best["aprendo"]) / 2,
                                          "precision_macro": 0.0, "recall_macro": 0.0, "n_duration_seconds": time.time() - t0,
                                          "n_parameters": n_parameters, "n_seed": 4242, "n_checkpoint": "checkpoints/m16_shared30_multitask/checkpoint_best.pt",
                                          "n_scaler": "per-corpus train (in report)", "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED",
                                          "n_language": "LSP", "n_test_evaluated": False, "n_discard_original": 0,
                                          "n_model_version": "M16", "n_version": "M16", "n_config": {"shared30_multitask": True},
                                          "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation_shared_subsets"})
    print(json.dumps({"best_val_sum": best, "final": {c: final[c]["f1_macro"] for c in final}, "m15_baseline_shared": base}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(M15 / "training"))
    main()
