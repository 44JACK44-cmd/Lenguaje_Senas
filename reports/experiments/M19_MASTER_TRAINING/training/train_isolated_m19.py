"""M18 isolated trainer (dashboard-compatible CLI).
Datasets: dgi/aprendo (M15 pools, vocab>=3), asl_dynamic (M18 cache, stratified split).
Optional SSL encoder init (--init-ssl path to encoder_best.pt) for TCN arch.
State/PAUSE/STOP/resume contract identical to M14-M16 (runs/<exp>/).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m19_common import M14, M16, M18, M19, ROOT, load_m1_models, load_m15_prep, load_training_util, setup_log, write_csv, write_json  # noqa: E402

M18DIR = M18
M18 = M19  # copied code below writes runs/checkpoints under the phase dir variable

PROFILES = {
    "fast": {"epochs": 30, "batch": 64, "lr": 2e-3, "patience": 8},
    "standard": {"epochs": 60, "batch": 32, "lr": 1e-3, "patience": 14},
    "extended": {"epochs": 100, "batch": 32, "lr": 1e-3, "patience": 20},
}


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_state(run_dir: Path, payload):
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "state.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(run_dir / "state.json")


def load_m16_model_cls():
    spec = importlib.util.spec_from_file_location("m16_trainer_for_m18", M16 / "training" / "train_m16.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model


class _ConformerClassifier(torch.nn.Module):
    """Light conformer-style encoder: proj -> 2 blocks (MHSA + depthwise conv FFN-ish) -> pooled head."""

    def __init__(self, in_dim, n_classes, d_model=64, dropout=0.25):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, d_model)
        layer = torch.nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                                                 dropout=dropout, batch_first=True, activation="gelu")
        self.attn = torch.nn.TransformerEncoder(layer, num_layers=2)
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(d_model, d_model, 5, padding=2, groups=d_model),
            torch.nn.GELU(), torch.nn.Conv1d(d_model, d_model, 1))
        self.norm = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(d_model, n_classes))

    def forward(self, x):
        h = self.proj(x)
        h = self.attn(h)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.head(self.norm(h).mean(dim=1))


def build_model(arch, in_dim, n_classes, dropout=0.25):
    if arch == "temporalcnn":
        mm = load_m1_models()
        return mm.TemporalCNN(in_dim, n_classes)
    if arch == "conformer":
        return _ConformerClassifier(in_dim, n_classes, dropout=dropout)
    Model = load_m16_model_cls()
    return Model(arch, in_dim, n_classes, dropout=dropout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dgi", "aprendo", "asl_dynamic"])
    ap.add_argument("--arch", required=True, choices=["tcn", "bilstm", "cnnbilstm", "transformer", "temporalcnn", "conformer"])
    ap.add_argument("--profile", default="standard", choices=list(PROFILES))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--scheduler", default="cosine", choices=["none", "cosine", "plateau"])
    ap.add_argument("--init-ssl", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    exp = args.exp or f"m19_{args.dataset}_{args.arch}_{args.profile}"
    run_dir = M18 / "runs" / exp
    ckpt_dir = M18 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    setup_log(f"train_{exp}")
    training = load_training_util()
    branch = "ASL" if args.dataset == "asl_dynamic" else "LSP"
    if args.dataset == "asl_dynamic":
        z = np.load(M18DIR / "features" / "asl_dynamic_bodyrel90_32.npz", allow_pickle=True)
        sample_ids = list(z["sample_ids"].astype(str)); labels = [str(x) for x in z["labels"].astype(str)]
        X = np.asarray(z["X"], dtype=np.float32)
        rng = np.random.default_rng(4242)
        by_class = {}
        for i, l in enumerate(labels):
            by_class.setdefault(l, []).append(i)
        splits = np.array(["train"] * len(labels), dtype=object)
        for cls in sorted(by_class):
            idxs = by_class[cls]
            perm = rng.permutation(len(idxs))
            n = len(idxs); ntr = int(n * 0.7); nva = int(n * 0.15)
            for j, p in enumerate(perm):
                splits[idxs[p]] = "train" if j < ntr else ("validation" if j < ntr + nva else "test")
        tc = Counter(l for l, s in zip(labels, splits) if s == "train")
        vocab = sorted(c for c, n in tc.items() if n >= 3)
        usable = np.array([l in set(vocab) for l in labels])
    else:
        prep15 = load_m15_prep()
        prep = prep15.prepare(args.dataset, vocab_min=3)
        _ids, Xall = prep15.load_features(args.dataset, "bodyrel90")
        idxmap = {s: i for i, s in enumerate(_ids)}
        X = np.asarray(Xall[[idxmap[s] for s in prep["sample_ids"]]], dtype=np.float32)
        sample_ids = prep["sample_ids"]; labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]; usable = prep["usable"]
    c2i = {c: i for i, c in enumerate(vocab)}
    keep = [i for i in range(len(labels)) if usable[i]]
    tr_idx = [i for i in keep if splits[i] == "train"]
    flat = X[tr_idx].reshape(-1, X.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
    np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="train_usable")
    Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
    idx = {"train": tr_idx, "validation": [i for i in keep if splits[i] == "validation"], "test": [i for i in keep if splits[i] == "test"]}
    y = {k: np.array([c2i[labels[i]] for i in v], dtype=int) for k, v in idx.items()}
    Xd = {k: Xs[v] for k, v in idx.items()}
    print(f"{exp}: train={len(idx['train'])} val={len(idx['validation'])} test_res={len(idx['test'])} vocab={len(vocab)} branch={branch}", flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(1)
    model = build_model(args.arch, int(X.shape[-1]), len(vocab), dropout=0.25)
    transfer_info = None
    if args.init_ssl:
        if args.arch != "tcn":
            raise ValueError("SSL init implemented for tcn arch")
        ck = torch.load(args.init_ssl, map_location="cpu", weights_only=False)
        enc = ck["encoder_state"] if isinstance(ck, dict) and "encoder_state" in ck else ck
        msd = model.tcn.state_dict()
        new_sd = dict(msd); copied = []
        for k, v in enc.items():
            if (k.startswith("input_proj.") or k.startswith("blocks.")) and k in msd and msd[k].shape == v.shape:
                new_sd[k] = v; copied.append(k)
        model.tcn.load_state_dict(new_sd)
        transfer_info = {"source": args.init_ssl, "n_copied_tensors": len(copied)}
        print("SSL TRANSFER", transfer_info, flush=True)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=(args.lr if args.lr is not None else prof["lr"]), weight_decay=5e-4)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=prof["epochs"])
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    cfg = {"dataset": args.dataset, "branch": branch, "arch": args.arch, "representation": "bodyrel90", "profile": prof,
           "seed": args.seed, "augment": bool(args.augment), "balanced": bool(args.balanced), "scheduler": args.scheduler,
           "init_ssl": args.init_ssl, "ssl_transfer": transfer_info, "n_parameters": n_parameters, "device": "cpu"}
    write_json(ckpt_dir / "config.json", cfg)
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})

    def predict(split_name):
        model.eval(); outs = []
        with torch.no_grad():
            arr = Xd[split_name]
            for s in range(0, len(arr), 128):
                outs.append(model(torch.from_numpy(arr[s:s + 128])).cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)

    class_counts = Counter(y["train"].tolist())
    w_per_sample = np.array([1.0 / class_counts[int(v)] for v in y["train"]], dtype=np.float64)
    w_per_sample = w_per_sample / w_per_sample.sum()
    start_epoch = 1; best_f1 = -1.0; best_epoch = 0; patience_left = prof["patience"]; history = []
    t_begin = time.time()
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch = int(ck["epoch"]) + 1; best_f1 = float(ck["best_f1"]); best_epoch = int(ck["best_epoch"]); history = list(ck.get("history", []))
        patience_left = prof["patience"] - (int(ck["epoch"]) - best_epoch)
        print(f"RESUMED from {ck['epoch']}", flush=True)

    def state(status, epoch, extra=None):
        payload = {"experiment": exp, "dataset": args.dataset, "branch": branch, "arch": args.arch, "profile": args.profile,
                   "status": status, "epoch": epoch, "epochs_total": prof["epochs"], "n_parameters": n_parameters, "device": "cpu",
                   "seed": args.seed, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "elapsed_s": time.time() - t_begin, "started_at": getattr(state, "_t0", now_iso()), "updated_at": now_iso(),
                   "n_train": len(idx["train"]), "n_val": len(idx["validation"]), "error": None}
        if extra:
            payload.update(extra)
        if epoch > 1 and history:
            per = payload["elapsed_s"] / max(1, epoch - 1)
            payload["eta_s"] = per * max(0, prof["epochs"] - epoch); payload["sec_per_epoch"] = per
        write_state(run_dir, payload)
        return payload
    state._t0 = now_iso()
    state("training", start_epoch - 1)
    stopped = False; epoch = start_epoch - 1
    aug_rng = np.random.default_rng(args.seed + 999)
    for epoch in range(start_epoch, prof["epochs"] + 1):
        if (run_dir / "STOP").exists():
            print("STOP flag", flush=True); stopped = True; break
        while (run_dir / "PAUSE").exists():
            state("paused", epoch - 1); time.sleep(1.0)
        ep_t0 = time.time(); model.train()
        rng = np.random.default_rng(args.seed + epoch)
        if args.balanced:
            perm = rng.choice(len(idx["train"]), size=len(idx["train"]), replace=True, p=w_per_sample)
        else:
            perm = rng.permutation(len(idx["train"]))
        Xtr = Xd["train"]; ytr = y["train"]
        seen = 0; correct = 0; loss_sum = 0.0
        for s in range(0, len(perm), prof["batch"]):
            part = perm[s:s + prof["batch"]]
            xb_np = Xtr[part].copy(); yb = torch.from_numpy(ytr[part].astype(np.int64))
            if args.augment:
                xb_np = xb_np + aug_rng.normal(0, 0.05, xb_np.shape).astype(np.float32)
                for bi in range(len(xb_np)):
                    if aug_rng.random() < 0.5:
                        L = xb_np.shape[1]; span = int(aug_rng.integers(2, 6)); st = int(aug_rng.integers(0, max(1, L - span)))
                        xb_np[bi, st:st + span] = 0.0
            xb = torch.from_numpy(xb_np)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            loss_sum += float(loss.item()) * len(part); seen += len(part)
            correct += int((logits.argmax(1).cpu().numpy() == ytr[part]).sum())
        val_logits = predict("validation")
        vm, _cm, _per = training.metric_bundle(y["validation"], val_logits.argmax(axis=1), vocab)
        with torch.no_grad():
            vl = float(loss_fn(torch.from_numpy(val_logits), torch.from_numpy(y["validation"].astype(np.int64))).item()) if len(idx["validation"]) else 0.0
        rec = {"epoch": epoch, "train_loss": loss_sum / max(1, seen), "train_accuracy": correct / max(1, seen),
               "val_loss": vl, "val_accuracy": vm["accuracy"], "val_macro_f1": vm["f1_macro"],
               "val_precision_macro": vm["precision_macro"], "val_recall_macro": vm["recall_macro"],
               "lr": float(optimizer.param_groups[0]["lr"]), "epoch_seconds": time.time() - ep_t0}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vm["f1_macro"] > best_f1 + 1e-12:
            best_f1 = float(vm["f1_macro"]); best_epoch = epoch; patience_left = prof["patience"]
            torch.save({"experiment": exp, "dataset": args.dataset, "branch": branch, "arch": args.arch, "kind": args.arch,
                        "feature": "bodyrel90", "representation": "bodyrel90", "classes": vocab, "tokens": vocab,
                        "n_classes": len(vocab), "n_features": int(X.shape[-1]),
                        "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_test": 0,
                        "n_best_epoch": epoch, "n_best_val_macro_f1": best_f1, "n_seed": args.seed, "n_parameters": n_parameters,
                        "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_scaler_fit": "train",
                        "state_dict": model.state_dict(), "n_config": cfg, "ssl_transfer": transfer_info,
                        "metadata": {"selection": "validation macro-F1", "test_evaluated": False}}, ckpt_dir / "checkpoint_best.pt")
        else:
            patience_left -= 1
        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(vm["f1_macro"])
            else:
                scheduler.step()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "epoch": epoch, "best_epoch": best_epoch, "best_f1": best_f1, "history": history}, run_dir / "last.pt")
        state("training", epoch, {"last": rec})
        if epoch == 1 or epoch % 10 == 0:
            print(f"{exp} epoch {epoch} loss={rec['train_loss']:.4f} val_f1={rec['val_macro_f1']:.4f} elapsed={time.time()-t_begin:.0f}s", flush=True)
        if patience_left <= 0:
            print(f"{exp} early stopping {epoch}", flush=True); break
    status = "stopped" if stopped else "completed"
    if (ckpt_dir / "checkpoint_best.pt").exists():
        best_ckpt = torch.load(ckpt_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"])
        val_logits = predict("validation")
        vm, _cm, per = training.metric_bundle(y["validation"], val_logits.argmax(axis=1), vocab)
        metrics = {"experiment": exp, "dataset": args.dataset, "branch": branch, "arch": args.arch, "kind": args.arch,
                   "feature": "bodyrel90", "representation": "bodyrel90", "n_classes": len(vocab), "n_features": int(X.shape[-1]),
                   "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_val": len(idx["validation"]), "n_test": 0,
                   "n_samples": len(idx["train"]) + len(idx["validation"]), "n_epochs": prof["epochs"], "n_epochs_run": epoch,
                   "n_best_epoch": best_epoch, "n_best_val_macro_f1": best_f1, "accuracy": vm["accuracy"],
                   "precision_macro": vm["precision_macro"], "recall_macro": vm["recall_macro"], "f1_macro": vm["f1_macro"],
                   "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": args.seed,
                   "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": f"checkpoints/{exp}/scaler_train_only.npz",
                   "ssl_transfer": transfer_info, "augment": bool(args.augment), "balanced": bool(args.balanced), "scheduler": args.scheduler,
                   "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": branch,
                   "n_test_evaluated": False, "n_scaler_leakage": 0, "n_discard_original": 0,
                   "n_model_version": "M18", "n_version": "M18", "n_config": cfg, "n_state": "VALIDATED_CANDIDATE",
                   "n_metric_split": "validation", "n_status_final": status}
        write_json(ckpt_dir / "metrics.json", metrics)
        write_csv(ckpt_dir / "per_class_metrics_val.csv", per)
        write_csv(ckpt_dir / "training_history.csv", history)
        state(status, epoch, {"final_val_macro_f1": vm["f1_macro"], "final_val_accuracy": vm["accuracy"]})
        print(f"done {exp} best_val_f1={best_f1:.4f} best_epoch={best_epoch}", flush=True)
    else:
        state("error", epoch, {"error": "no checkpoint"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
