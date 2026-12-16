"""M19 Block H(2): conditional pose-sequence generation model (reconstruction).
GRU decoder conditioned on a gloss embedding generates bodyrel90 frame sequences
(teacher-forced next-frame prediction). Trained on pooled DGI+Aprendo usable
isolated clips (upper-folded gloss vocab >=5 pooled train samples). Evaluated by
validation reconstruction MSE vs a class-mean baseline. This is a pose-sequence
model, NOT validated signing generation; retrieval planner remains the baseline.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from m19_common import M19, load_m15_prep, setup_log, write_json  # noqa: E402

EPOCHS = 30
BATCH = 64


class PoseGenerator(nn.Module):
    def __init__(self, n_gloss, in_dim=90, emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(n_gloss, emb)
        self.init_h = nn.Linear(emb, hidden)
        self.cell = nn.GRUCell(in_dim + emb, hidden)
        self.out = nn.Linear(hidden, in_dim)

    def forward(self, gloss_ids, frames):
        # frames: (B,T,90) scaled; predict frames 1..T-1 from frame0..T-2 teacher forcing
        e = self.emb(gloss_ids)
        h = torch.tanh(self.init_h(e))
        outs = []
        for t in range(frames.size(1) - 1):
            inp = torch.cat([frames[:, t], e], dim=1)
            h = self.cell(inp, h)
            outs.append(self.out(h))
        return torch.stack(outs, dim=1)


def main():
    setup_log("train_generation_m19")
    prep15 = load_m15_prep()
    Xs, labels_all, tags = [], [], []
    for dataset in ["dgi", "aprendo"]:
        prep = prep15.prepare(dataset, vocab_min=3)
        _ids, Xall = prep15.load_features(dataset, "bodyrel90")
        idx = {s: i for i, s in enumerate(_ids)}
        Xd = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
        for i in range(len(prep["sample_ids"])):
            if prep["usable"][i]:
                Xs.append(Xd[i]); labels_all.append(prep["labels"][i].upper()); tags.append(str(prep["splits"][i]))
    X = np.stack(Xs); tags = np.array(tags)
    cnt = Counter(l for l, t in zip(labels_all, tags) if t == "train")
    vocab = sorted(c for c, n in cnt.items() if n >= 5)
    vset = set(vocab); g2i = {g: i for i, g in enumerate(vocab)}
    keep = [i for i, l in enumerate(labels_all) if l in vset]
    X = X[keep]; labels_all = [labels_all[i] for i in keep]; tags = tags[keep]
    tr = np.where(tags == "train")[0]; va = np.where(tags == "validation")[0]
    flat = X[tr].reshape(-1, 90)
    mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
    Xs_all = ((X - mean) / (std + 1e-6)).astype(np.float32)
    yg = np.array([g2i[l] for l in labels_all], dtype=int)
    print(f"generation pool train={len(tr)} val={len(va)} gloss_vocab={len(vocab)}", flush=True)
    exp = "m19_generation_gru_pose"
    run_dir = M19 / "runs" / exp; ckpt_dir = M19 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="train_usable_pooled")
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)
    model = PoseGenerator(len(vocab))
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    history = []; t_begin = time.time(); best = float("inf"); best_epoch = 0; best_state = None
    # class-mean baseline val MSE (predict train class mean sequence)
    class_means = {}
    for g in vocab:
        rows_g = tr[yg[tr] == g2i[g]]
        if len(rows_g):
            class_means[g] = Xs_all[rows_g].mean(axis=0)
    base_err = []
    for i in va:
        if labels_all[i] in class_means:
            base_err.append(float(np.mean((Xs_all[i] - class_means[labels_all[i]]) ** 2)))
    baseline_mse = float(np.mean(base_err)) if base_err else None
    print(f"class-mean baseline val MSE={baseline_mse}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        perm = rng.permutation(len(tr))
        tot = 0.0; seen = 0
        for s in range(0, len(perm), BATCH):
            part = tr[perm[s:s + BATCH]]
            xb = torch.from_numpy(Xs_all[part]); gb = torch.from_numpy(yg[part].astype(np.int64))
            opt.zero_grad()
            pred = model(gb, xb)
            loss = torch.nn.functional.mse_loss(pred, xb[:, 1:])
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss.item()) * len(part); seen += len(part)
        sched.step()
        model.eval()
        vtot, vseen = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va), BATCH):
                part = va[s:s + BATCH]
                xb = torch.from_numpy(Xs_all[part]); gb = torch.from_numpy(yg[part].astype(np.int64))
                pred = model(gb, xb)
                vtot += float(torch.nn.functional.mse_loss(pred, xb[:, 1:], reduction="sum").item()); vseen += xb[:, 1:].numel()
        val_mse = vtot / max(1, vseen)
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_loss": val_mse, "val_accuracy": 0.0, "val_macro_f1": 0.0,
               "lr": float(opt.param_groups[0]["lr"]), "metric_type": "pose_recon_mse"}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if val_mse < best:
            best = val_mse; best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        payload = {"experiment": exp, "dataset": "dgi+aprendo_isolated", "branch": "LSP", "arch": "gru_pose_generator",
                   "profile": "standard", "status": "training", "epoch": epoch, "epochs_total": EPOCHS,
                   "n_parameters": n_parameters, "device": "cpu", "seed": 4242, "best_epoch": best_epoch,
                   "best_val_macro_f1": 0.0, "best_val_recon_mse": best, "elapsed_s": time.time() - t_begin,
                   "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_train": int(len(tr)), "n_val": int(len(va)),
                   "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
        if epoch == 1 or epoch % 10 == 0:
            print(f"generation epoch {epoch} train_mse={rec['train_loss']:.4f} val_mse={val_mse:.4f} (baseline {baseline_mse})", flush=True)
    torch.save({"experiment": exp, "arch": "gru_pose_generator", "kind": "gru_pose_generator", "vocab": vocab,
                "state_dict": best_state, "n_parameters": n_parameters, "n_label_verified": False,
                "note": "conditional pose-sequence reconstruction model; NOT validated signing generation"}, ckpt_dir / "checkpoint_best.pt")
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})
    metrics = {"experiment": exp, "dataset": "DGI156+Aprendo_isolated", "branch": "LSP", "arch": "gru_pose_generator", "kind": "gru_pose_generator",
               "feature": "bodyrel90", "n_classes": len(vocab), "n_features": 90, "n_train": int(len(tr)), "n_validation": int(len(va)), "n_val": int(len(va)), "n_test": 0,
               "n_samples": int(len(tr) + len(va)), "n_epochs": EPOCHS, "n_epochs_run": EPOCHS, "n_best_epoch": best_epoch,
               "n_best_val_recon_mse": best, "n_class_mean_baseline_val_mse": baseline_mse,
               "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
               "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": f"checkpoints/{exp}/scaler_train_only.npz",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "LSP",
               "n_test_evaluated": False, "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19",
               "n_config": {"epochs": EPOCHS, "batch": BATCH}, "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation_recon"}
    write_json(ckpt_dir / "metrics.json", metrics)
    with open(ckpt_dir / "training_history.csv", "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,lr\n")
        for r in history:
            f.write(f"{r['epoch']},{r['train_loss']},{r['val_loss']},{r['lr']}\n")
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"generation done best_val_mse={best:.4f}@{best_epoch} baseline={baseline_mse}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
