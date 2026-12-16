"""M18 Block B: masked keypoint modeling (SSL) on LSP train-split isolated
sequences (DGI + Aprendo bodyrel90, 32 frames). TCN encoder (M5) + linear
decoder; loss = MSE on masked frames only. Validation = reconstruction MSE
on held-out val splits (never test). Encoder exported for fine-tuning.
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
from m18_common import M18, load_m15_prep, load_m5_tcn, setup_log, write_json  # noqa: E402

EXP = "m18_ssl_tcn_masked"
EPOCHS = 40
BATCH = 64
MASK_FRAC = 0.4


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def main():
    setup_log("train_ssl_m18")
    prep15 = load_m15_prep()
    Xs, split_tags = [], []
    for dataset in ["dgi", "aprendo"]:
        prep = prep15.prepare(dataset, vocab_min=3)
        _ids, Xall = prep15.load_features(dataset, "bodyrel90")
        idx = {s: i for i, s in enumerate(_ids)}
        Xd = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
        for i in range(len(prep["sample_ids"])):
            if prep["usable"][i] and prep["splits"][i] in ("train", "validation"):
                Xs.append(Xd[i]); split_tags.append(str(prep["splits"][i]))
    X = np.stack(Xs)
    split_tags = np.array(split_tags)
    tr = np.where(split_tags == "train")[0]; va = np.where(split_tags == "validation")[0]
    flat = X[tr].reshape(-1, 90)
    mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
    Xs_all = ((X - mean) / (std + 1e-6)).astype(np.float32)
    print(f"SSL pool train={len(tr)} val={len(va)}", flush=True)
    run_dir = M18 / "runs" / EXP; ckpt_dir = M18 / "checkpoints" / EXP
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="ssl_train_pool")
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)

    class MaskedTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.tcn = load_m5_tcn().TCNClassifier(90, 2, channels=64, dropout=0.1)
            self.decoder = nn.Linear(64, 90)

        def forward(self, x):
            h = self.tcn.encode(x)
            return self.decoder(h)

    model = MaskedTCN()
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    history = []
    t_begin = time.time()
    va_sub = va[:800]
    best_mse = float("inf"); best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        perm = rng.permutation(len(tr))
        tot = 0.0; seen = 0
        for s in range(0, len(perm), BATCH):
            part = tr[perm[s:s + BATCH]]
            xb = torch.from_numpy(Xs_all[part].copy())
            mask = torch.from_numpy((rng.random(xb.shape[:2]) < MASK_FRAC).astype(np.float32))
            x_in = xb * (1 - mask.unsqueeze(-1))
            optimizer.zero_grad()
            recon = model(x_in)
            loss = (((recon - xb) ** 2) * mask.unsqueeze(-1)).sum() / mask.sum().clamp(min=1) / 90.0
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite SSL loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            tot += float(loss.item()) * len(part) * 90; seen += len(part)
        scheduler.step()
        # val recon MSE (masked protocol, fixed rng seed for comparability)
        model.eval()
        vrng = np.random.default_rng(777)
        vtot = 0.0; vseen = 0
        with torch.no_grad():
            for s in range(0, len(va_sub), BATCH):
                part = va_sub[s:s + BATCH]
                xb = torch.from_numpy(Xs_all[part].copy())
                mask = torch.from_numpy((vrng.random(xb.shape[:2]) < MASK_FRAC).astype(np.float32))
                recon = model(xb * (1 - mask.unsqueeze(-1)))
                vtot += float((((recon - xb) ** 2) * mask.unsqueeze(-1)).sum().item()); vseen += int(mask.sum().item()) * 90
        val_mse = vtot / max(1, vseen)
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen) / 90.0, "val_loss": val_mse,
               "val_accuracy": 0.0, "val_macro_f1": 0.0, "lr": float(optimizer.param_groups[0]["lr"]),
               "epoch_seconds": 0.0, "metric_type": "masked_recon_mse"}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if val_mse < best_mse:
            best_mse = val_mse; best_epoch = epoch
            torch.save({"encoder_state": model.tcn.state_dict(), "scaler_mean": mean, "scaler_std": std,
                        "arch": "tcn", "kind": "tcn", "n_features": 90, "experiment": EXP},
                       ckpt_dir / "encoder_best.pt")
        payload = {"experiment": EXP, "dataset": "dgi+aprendo_train", "branch": "LSP", "arch": "ssl_tcn_masked",
                   "profile": "standard", "status": "training", "epoch": epoch, "epochs_total": EPOCHS,
                   "n_parameters": n_parameters, "device": "cpu", "seed": 4242, "best_epoch": best_epoch,
                   "best_val_macro_f1": 0.0, "best_val_recon_mse": best_mse, "elapsed_s": time.time() - t_begin,
                   "updated_at": now_iso(), "n_train": int(len(tr)), "n_val": int(len(va)), "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(run_dir / "state.json")
        if epoch == 1 or epoch % 10 == 0:
            print(f"SSL epoch {epoch} train_mse={rec['train_loss']:.4f} val_mse={val_mse:.4f} best={best_mse:.4f}@{best_epoch}", flush=True)
    metrics = {"experiment": EXP, "dataset": "dgi+aprendo_train", "branch": "LSP", "arch": "ssl_tcn_masked", "kind": "ssl_tcn_masked",
               "feature": "bodyrel90", "n_classes": 0, "n_features": 90, "n_train": int(len(tr)), "n_validation": int(len(va)), "n_val": int(len(va)), "n_test": 0,
               "n_samples": int(len(tr) + len(va)), "n_epochs": EPOCHS, "n_epochs_run": EPOCHS, "n_best_epoch": best_epoch,
               "n_best_val_recon_mse": best_mse, "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
               "n_checkpoint": f"checkpoints/{EXP}/encoder_best.pt", "n_scaler": f"checkpoints/{EXP}/scaler_train_only.npz",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "LSP",
               "n_test_evaluated": False, "n_discard_original": 0, "n_model_version": "M18", "n_version": "M18",
               "n_config": {"epochs": EPOCHS, "batch": BATCH, "mask_frac": MASK_FRAC, "lr": 1e-3},
               "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation_recon"}
    write_json(ckpt_dir / "metrics.json", metrics)
    with open(ckpt_dir / "training_history.csv", "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,lr\n")
        for r in history:
            f.write(f"{r['epoch']},{r['train_loss']},{r['val_loss']},{r['lr']}\n")
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"SSL done best_val_mse={best_mse:.4f} epoch={best_epoch}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
