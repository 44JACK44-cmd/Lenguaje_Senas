"""M19 Block B(2): contrastive SSL (SimCLR-style) on LSP train-pool sequences
+ unlabeled Sesiones windows + FAHXZY sequences (SSL-only sources).
Two augmented views (noise + frame masking); InfoNCE on pooled TCN embeddings.
Validation = contrastive loss on labeled val splits. Encoder exported.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m19_common import M19, load_m15_prep, load_m5_tcn, setup_log, write_json  # noqa: E402

EXP = "m19_ssl_contrastive"
EPOCHS = 30
BATCH = 128
TEMP = 0.2


def now_iso():
    return datetime.now(timezone.utc).isoformat()


class ContrastiveTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.tcn = load_m5_tcn().TCNClassifier(90, 2, channels=64, dropout=0.1)
        self.proj = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))

    def encode(self, x):
        return self.tcn.encode(x)

    def embed(self, x):
        h = self.tcn.encode(x).mean(dim=1)
        return torch.nn.functional.normalize(self.proj(h), dim=1)


def augment(x, rng):
    arr = x.copy()
    arr = arr + rng.normal(0, 0.08, arr.shape).astype(np.float32)
    for bi in range(len(arr)):
        if rng.random() < 0.7:
            span = int(rng.integers(3, 9)); st = int(rng.integers(0, max(1, 32 - span)))
            arr[bi, st:st + span] = 0.0
    return arr


def main():
    setup_log("train_contrastive_m19")
    prep15 = load_m15_prep()
    Xs, tags = [], []
    for dataset in ["dgi", "aprendo"]:
        prep = prep15.prepare(dataset, vocab_min=3)
        _ids, Xall = prep15.load_features(dataset, "bodyrel90")
        idx = {s: i for i, s in enumerate(_ids)}
        Xd = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
        for i in range(len(prep["sample_ids"])):
            if prep["usable"][i] and prep["splits"][i] in ("train", "validation"):
                Xs.append(Xd[i]); tags.append(("train" if prep["splits"][i] == "train" else "val", dataset))
    # unlabeled SSL-only sources -> train pool
    for cache_name, tag in [("sesiones_windows_bodyrel90.npz", "sesiones"), ("fahxzy_bodyrel90_32.npz", "fahxzy")]:
        z = np.load(M19 / "features" / cache_name, allow_pickle=True)
        Xall = np.asarray(z["X"], dtype=np.float32)
        for i in range(len(Xall)):
            Xs.append(Xall[i]); tags.append(("train", tag))
        print(f"{tag} windows added: {len(Xall)}", flush=True)
    X = np.stack(Xs)
    tr = np.array([i for i, t in enumerate(tags) if t[0] == "train"])
    va = np.array([i for i, t in enumerate(tags) if t[0] == "val"][:800])
    flat = X[tr].reshape(-1, 90)
    mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
    Xs_all = ((X - mean) / (std + 1e-6)).astype(np.float32)
    print(f"contrastive pool train={len(tr)} val={len(va)}", flush=True)
    run_dir = M19 / "runs" / EXP; ckpt_dir = M19 / "checkpoints" / EXP
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="ssl_train_pool")
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)
    model = ContrastiveTCN()
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history = []; t_begin = time.time(); best = float("inf"); best_epoch = 0

    def info_nce(z1, z2):
        n = z1.size(0)
        z = torch.cat([z1, z2], dim=0)
        sim = z @ z.t() / TEMP
        sim.fill_diagonal_(-1e9)
        labels = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
        return torch.nn.functional.cross_entropy(sim, labels)

    def val_loss():
        model.eval()
        vrng = np.random.default_rng(777)
        tot, seen = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va), BATCH):
                part = va[s:s + BATCH]
                a = torch.from_numpy(augment(Xs_all[part], vrng)); b = torch.from_numpy(augment(Xs_all[part], vrng))
                tot += float(info_nce(model.embed(a), model.embed(b)).item()) * len(part); seen += len(part)
        return tot / max(1, seen)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        perm = rng.permutation(len(tr))
        tot = 0.0; seen = 0
        for s in range(0, len(perm), BATCH):
            part = tr[perm[s:s + BATCH]]
            a = torch.from_numpy(augment(Xs_all[part], rng)); b = torch.from_numpy(augment(Xs_all[part], rng))
            optimizer.zero_grad()
            loss = info_nce(model.embed(a), model.embed(b))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite contrastive loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            tot += float(loss.item()) * len(part); seen += len(part)
        scheduler.step()
        vl = val_loss()
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_loss": vl, "val_accuracy": 0.0, "val_macro_f1": 0.0,
               "lr": float(optimizer.param_groups[0]["lr"]), "metric_type": "contrastive_nce"}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vl < best:
            best = vl; best_epoch = epoch
            torch.save({"encoder_state": model.tcn.state_dict(), "proj_state": model.proj.state_dict(),
                        "scaler_mean": mean, "scaler_std": std, "arch": "tcn", "kind": "tcn", "n_features": 90, "experiment": EXP},
                       ckpt_dir / "encoder_best.pt")
        payload = {"experiment": EXP, "dataset": "lsp_ssl_pool", "branch": "LSP", "arch": "contrastive_tcn", "profile": "standard",
                   "status": "training", "epoch": epoch, "epochs_total": EPOCHS, "n_parameters": n_parameters, "device": "cpu",
                   "seed": 4242, "best_epoch": best_epoch, "best_val_macro_f1": 0.0, "best_val_contrastive_loss": best,
                   "elapsed_s": time.time() - t_begin, "updated_at": now_iso(), "n_train": int(len(tr)), "n_val": int(len(va)),
                   "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
        if epoch == 1 or epoch % 10 == 0:
            print(f"contrastive epoch {epoch} train={rec['train_loss']:.3f} val={vl:.3f} best={best:.3f}@{best_epoch}", flush=True)
    metrics = {"experiment": EXP, "dataset": "lsp_ssl_pool+sesiones+fahxzy", "branch": "LSP", "arch": "contrastive_tcn", "kind": "ssl_contrastive",
               "feature": "bodyrel90", "n_classes": 0, "n_features": 90, "n_train": int(len(tr)), "n_validation": int(len(va)), "n_val": int(len(va)), "n_test": 0,
               "n_samples": int(len(tr) + len(va)), "n_epochs": EPOCHS, "n_epochs_run": EPOCHS, "n_best_epoch": best_epoch,
               "n_best_val_contrastive_loss": best, "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
               "n_checkpoint": f"checkpoints/{EXP}/encoder_best.pt", "n_scaler": f"checkpoints/{EXP}/scaler_train_only.npz",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "LSP",
               "n_test_evaluated": False, "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19",
               "n_config": {"epochs": EPOCHS, "batch": BATCH, "temperature": TEMP}, "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation_contrastive"}
    write_json(ckpt_dir / "metrics.json", metrics)
    with open(ckpt_dir / "training_history.csv", "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,lr\n")
        for r in history:
            f.write(f"{r['epoch']},{r['train_loss']},{r['val_loss']},{r['lr']}\n")
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"contrastive done best_val={best:.4f}@{best_epoch}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
