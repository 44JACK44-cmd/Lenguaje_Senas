"""M14 isolated-sign trainer (LSP branches DGI/Aprendo + ASL SignAlphaSet).

Per-epoch state written atomically to runs/<exp>/state.json for the live
dashboard; history appended to runs/<exp>/history.jsonl. Pause/resume/stop via
flag files runs/<exp>/PAUSE and runs/<exp>/STOP (checked between epochs).
--resume reloads runs/<exp>/last.pt (model+optimizer+epoch+best+history).
Selection by validation macro-F1 (early stopping). Test NOT evaluated here.
Profiles: fast (30 ep, bs64, lr2e-3, patience8), standard (60, 32, 1e-3, 14),
extended (120, 32, 1e-3, 25). Scaler (sequence datasets) fit on train only;
ASL images scaled by fixed /255 (preprocessing in data_prep, no fitted stats).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m14_common import M14, ROOT, load_m5_tcn, load_training, setup_log, write_csv, write_json  # noqa: E402
import data_prep  # noqa: E402

PROFILES = {
    "fast": {"epochs": 30, "batch": 64, "lr": 2e-3, "patience": 8},
    "standard": {"epochs": 60, "batch": 32, "lr": 1e-3, "patience": 14},
    "extended": {"epochs": 120, "batch": 32, "lr": 1e-3, "patience": 25},
}
BRANCH = {"dgi": "LSP", "aprendo": "LSP", "asl_alpha": "ASL"}


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_state(run_dir: Path, payload):
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "state.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(run_dir / "state.json")


class SeqClassifier(nn.Module):
    def __init__(self, arch, in_dim, n_classes):
        super().__init__()
        self.arch = arch
        if arch == "tcn":
            self.tcn = load_m5_tcn().TCNClassifier(in_dim, n_classes, channels=64, dropout=0.2)
        elif arch == "bilstm":
            self.proj = nn.Linear(in_dim, 64)
            self.lstm = nn.LSTM(64, 64, num_layers=2, bidirectional=True, dropout=0.2, batch_first=True)
            self.head = nn.Linear(128, n_classes)
        elif arch == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim * 2, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))
        else:
            raise ValueError(arch)

    def forward(self, x):
        if self.arch == "tcn":
            return self.tcn(x)
        if self.arch == "mlp":
            pooled = torch.cat([x.mean(dim=1), x.std(dim=1)], dim=1)
            return self.net(pooled)
        h, _ = self.lstm(self.proj(x))
        return self.head(h.mean(dim=1))


class AslCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
            nn.Flatten(), nn.Linear(128 * 16, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.net(x)


def metric_bundle_safe(training, y_true, y_pred, classes):
    return training.metric_bundle(y_true, y_pred, classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dgi", "aprendo", "asl_alpha"])
    ap.add_argument("--arch", required=True)
    ap.add_argument("--profile", default="standard", choices=list(PROFILES))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    exp = args.exp or f"m14_{args.dataset}_{args.arch}_{args.profile}"
    run_dir = M14 / "runs" / exp
    ckpt_dir = M14 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    setup_log(f"train_{exp}")
    training = load_training()
    prep = data_prep.prepare(args.dataset)
    X = np.asarray(prep["X"], dtype=np.float32)
    labels = prep["labels"]
    splits = prep["splits"]
    vocab = prep["vocab"]
    vocab_set = set(vocab)
    c2i = {c: i for i, c in enumerate(vocab)}
    keep = [i for i, l in enumerate(labels) if l in vocab_set]
    # scaler train only (sequence datasets); ASL already /255
    is_asl = args.dataset == "asl_alpha"
    if not is_asl:
        tr_idx = [i for i in keep if splits[i] == "train"]
        flat = X[tr_idx].reshape(-1, X.shape[-1])
        mean = flat.mean(axis=0).astype(np.float32)
        std = flat.std(axis=0).astype(np.float32)
        np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="train")
    else:
        mean = np.zeros((1,), np.float32); std = np.ones((1,), np.float32)
    def scaled(idx_list):
        Xi = X[idx_list]
        if is_asl:
            return Xi
        return ((Xi - mean) / (std + 1e-6)).astype(np.float32)
    idx = {"train": [i for i in keep if splits[i] == "train"],
           "validation": [i for i in keep if splits[i] == "validation"],
           "test": [i for i in keep if splits[i] == "test"]}
    y = {k: np.array([c2i[labels[i]] for i in v], dtype=int) for k, v in idx.items()}
    Xd = {k: scaled(v) for k, v in idx.items()}
    print(f"{exp}: train={len(idx['train'])} val={len(idx['validation'])} test_reserved={len(idx['test'])} vocab={len(vocab)} arch={args.arch} profile={args.profile}", flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(1)
    n_classes = len(vocab)
    if is_asl:
        if args.arch != "cnn":
            raise ValueError("asl_alpha requires --arch cnn")
        model = AslCNN(n_classes)
    else:
        model = SeqClassifier(args.arch, int(X.shape[-1]), n_classes)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=prof["lr"], weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    device = "cpu"

    def predict(idxs, split_name):
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(idxs), 128):
                part = idxs[s:s + 128]
                xb = torch.from_numpy(Xd[split_name][s:s + 128])
                if is_asl:
                    xb = xb.unsqueeze(1)
                outs.append(model(xb).cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0, n_classes), np.float32)

    cfg = {"dataset": args.dataset, "branch": BRANCH[args.dataset], "arch": args.arch, "profile": prof,
           "seed": args.seed, "n_vocab": n_classes, "n_parameters": n_parameters, "device": device}
    write_json(ckpt_dir / "config.json", cfg)
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})

    start_epoch = 1
    best_f1 = -1.0; best_epoch = 0; patience_left = prof["patience"]
    history = []
    t_begin = time.time()
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = int(ck["epoch"]) + 1
        best_f1 = float(ck["best_f1"]); best_epoch = int(ck["best_epoch"])
        history = list(ck.get("history", []))
        patience_left = prof["patience"] - (int(ck["epoch"]) - best_epoch)
        print(f"RESUMED from epoch {ck['epoch']} best={best_epoch} f1={best_f1:.4f}", flush=True)

    def state(status, epoch, extra=None):
        payload = {"experiment": exp, "dataset": args.dataset, "branch": BRANCH[args.dataset], "arch": args.arch,
                   "profile": args.profile, "status": status, "epoch": epoch, "epochs_total": prof["epochs"],
                   "n_parameters": n_parameters, "device": device, "seed": args.seed,
                   "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "elapsed_s": time.time() - t_begin, "started_at": getattr(state, "_t0", now_iso()),
                   "updated_at": now_iso(), "n_train": len(idx["train"]), "n_val": len(idx["validation"]),
                   "error": None}
        if extra:
            payload.update(extra)
        if epoch > 1 and history:
            per = payload["elapsed_s"] / max(1, epoch - 1)
            payload["eta_s"] = per * max(0, prof["epochs"] - epoch)
            payload["sec_per_epoch"] = per
        write_state(run_dir, payload)
        return payload
    state._t0 = now_iso()
    state("training" if start_epoch == 1 else "resumed", start_epoch - 1)

    stopped = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, prof["epochs"] + 1):
        if (run_dir / "STOP").exists():
            print(f"STOP flag at epoch {epoch}: saving state and exiting", flush=True)
            stopped = True
            break
        while (run_dir / "PAUSE").exists():
            state("paused", epoch - 1)
            time.sleep(1.0)
        ep_t0 = time.time()
        model.train()
        rng = np.random.default_rng(args.seed + epoch)
        perm = rng.permutation(len(idx["train"]))
        Xtr = Xd["train"]; ytr = y["train"]
        seen = 0; correct = 0; loss_sum = 0.0
        for s in range(0, len(perm), prof["batch"]):
            part = perm[s:s + prof["batch"]]
            xb = torch.from_numpy(Xtr[part]); yb = torch.from_numpy(ytr[part].astype(np.int64))
            if is_asl:
                xb = xb.unsqueeze(1)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(part); seen += len(part)
            correct += int((logits.argmax(1).cpu().numpy() == ytr[part]).sum())
        val_logits = predict(idx["validation"], "validation")
        val_pred = val_logits.argmax(axis=1)
        # val loss
        model.eval()
        with torch.no_grad():
            vl = loss_fn(torch.from_numpy(val_logits), torch.from_numpy(y["validation"].astype(np.int64))).item() if len(idx["validation"]) else 0.0
        vm, _cm, _per = metric_bundle_safe(training, y["validation"], val_pred, vocab)
        lr_now = float(optimizer.param_groups[0]["lr"])
        rec = {"epoch": epoch, "train_loss": loss_sum / max(1, seen), "train_accuracy": correct / max(1, seen),
               "val_loss": float(vl), "val_accuracy": vm["accuracy"], "val_macro_f1": vm["f1_macro"],
               "val_precision_macro": vm["precision_macro"], "val_recall_macro": vm["recall_macro"],
               "lr": lr_now, "epoch_seconds": time.time() - ep_t0}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vm["f1_macro"] > best_f1 + 1e-12:
            best_f1 = float(vm["f1_macro"]); best_epoch = epoch; patience_left = prof["patience"]
            torch.save({"experiment": exp, "dataset": args.dataset, "branch": BRANCH[args.dataset], "arch": args.arch,
                        "kind": args.arch, "feature": "signalpha_gray32" if is_asl else "hands_bodyrel90_32",
                        "classes": vocab, "tokens": vocab, "n_classes": n_classes,
                        "n_features": int(X.shape[-1]) if not is_asl else 1,
                        "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_test": 0,
                        "n_best_epoch": epoch, "n_best_val_macro_f1": best_f1, "n_seed": args.seed,
                        "n_parameters": n_parameters, "n_label_verified": False,
                        "label_status": "PROVISIONAL_UNVERIFIED", "n_scaler_fit": "not_applicable_fixed_255" if is_asl else "train",
                        "state_dict": model.state_dict(), "n_config": cfg,
                        "metadata": {"split": "grouped (see data_prep)", "selection": "validation macro-F1", "test_evaluated": False}},
                       ckpt_dir / "checkpoint_best.pt")
        else:
            patience_left -= 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                    "best_epoch": best_epoch, "best_f1": best_f1, "history": history}, run_dir / "last.pt")
        state("training", epoch, {"last": rec})
        if epoch == 1 or epoch % 5 == 0 or epoch == prof["epochs"]:
            print(f"{exp} epoch {epoch}/{prof['epochs']} train_loss={rec['train_loss']:.4f} val_f1={rec['val_macro_f1']:.4f} val_acc={rec['val_accuracy']:.4f} elapsed={time.time()-t_begin:.0f}s", flush=True)
        if patience_left <= 0:
            print(f"{exp} early stopping epoch {epoch}", flush=True)
            break
    status = "stopped" if stopped else "completed"
    if (ckpt_dir / "checkpoint_best.pt").exists():
        best_ckpt = torch.load(ckpt_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"])
        val_logits = predict(idx["validation"], "validation")
        vm, _cm, per = metric_bundle_safe(training, y["validation"], val_logits.argmax(axis=1), vocab)
        metrics = {"experiment": exp, "dataset": args.dataset, "branch": BRANCH[args.dataset], "arch": args.arch, "kind": args.arch,
                   "feature": "signalpha_gray32" if is_asl else "hands_bodyrel90_32",
                   "n_classes": n_classes, "n_features": int(X.shape[-1]) if not is_asl else 1,
                   "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_val": len(idx["validation"]), "n_test": 0,
                   "n_samples": len(idx["train"]) + len(idx["validation"]),
                   "n_epochs": prof["epochs"], "n_epochs_run": epoch, "n_best_epoch": best_epoch,
                   "n_best_val_macro_f1": best_f1, "accuracy": vm["accuracy"], "precision_macro": vm["precision_macro"],
                   "recall_macro": vm["recall_macro"], "f1_macro": vm["f1_macro"],
                   "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": args.seed,
                   "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt",
                   "n_scaler": f"checkpoints/{exp}/scaler_train_only.npz" if not is_asl else "fixed_/255",
                   "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": BRANCH[args.dataset],
                   "n_test_evaluated": False, "n_scaler_leakage": 0, "n_discard_original": 0,
                   "n_model_version": "M14", "n_version": "M14", "n_config": cfg, "n_state": "VALIDATED_CANDIDATE",
                   "n_metric_split": "validation", "n_status_final": status}
        write_json(ckpt_dir / "metrics.json", metrics)
        write_csv(ckpt_dir / "per_class_metrics_val.csv", per)
        write_csv(ckpt_dir / "training_history.csv", history)
        state(status, epoch, {"final_val_macro_f1": vm["f1_macro"], "final_val_accuracy": vm["accuracy"]})
        print(f"done {exp} best_val_f1={best_f1:.4f} best_epoch={best_epoch} status={status}", flush=True)
    else:
        state("error", epoch, {"error": "no checkpoint saved"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
