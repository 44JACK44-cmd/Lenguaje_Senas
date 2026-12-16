"""M15 isolated trainer: representation ablation, new architectures,
augmentation, class-balanced sampling, LR schedulers, cross-dataset transfer.
State/flags identical contract to M14 (runs/<exp>/state.json, PAUSE/STOP,
--resume from last.pt). Selection by validation macro-F1. Test untouched.
"""
from __future__ import annotations

import argparse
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
from m16_common import M14, M15, M16, ROOT, load_m1_models, load_m5_tcn, load_m15_prep, load_training_util, setup_log, write_csv, write_json  # noqa: E402

prep_m15 = load_m15_prep()
M15DIR = M15  # alias: copied-from-M15 code below references M15 for run/ckpt dirs; repointed after this line
M15 = M16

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


class Model(nn.Module):
    def __init__(self, arch, in_dim, n_classes, dropout=0.25):
        super().__init__()
        self.arch = arch
        if arch == "tcn":
            self.tcn = load_m5_tcn().TCNClassifier(in_dim, n_classes, channels=64, dropout=dropout)
        elif arch == "bilstm":
            self.proj = nn.Linear(in_dim, 64)
            self.lstm = nn.LSTM(64, 64, num_layers=2, bidirectional=True, dropout=dropout, batch_first=True)
            self.head = nn.Linear(128, n_classes)
        elif arch == "cnnbilstm":
            self.conv = nn.Sequential(nn.Conv1d(in_dim, 64, 5, padding=2), nn.GELU(), nn.Dropout(dropout))
            self.lstm = nn.LSTM(64, 64, num_layers=1, bidirectional=True, dropout=dropout, batch_first=True)
            self.head = nn.Linear(128, n_classes)
        elif arch == "transformer":
            mm = load_m1_models()
            self.lt = mm.LightTransformer(in_dim, n_classes, d_model=48, nhead=4, n_layers=2, dropout=0.15, max_len=64)
        else:
            raise ValueError(arch)

    def forward(self, x):
        if self.arch == "tcn":
            return self.tcn(x)
        if self.arch == "transformer":
            return self.lt(x)
        if self.arch == "cnnbilstm":
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            h, _ = self.lstm(h)
            return self.head(h.mean(dim=1))
        h, _ = self.lstm(self.proj(x))
        return self.head(h.mean(dim=1))


def transfer_encoder(model, src_exp, src_root):
    ck = torch.load(src_root / "checkpoints" / src_exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck["n_state_dict"]
    copied, skipped = [], []
    if model.arch == "tcn":
        enc_sd = model.tcn.state_dict()
        new_sd = dict(enc_sd)
        for k, v in sd.items():
            kk = k[4:] if k.startswith("tcn.") else k
            if (kk.startswith("input_proj.") or kk.startswith("blocks.")) and kk in enc_sd and enc_sd[kk].shape == v.shape:
                new_sd[kk] = v; copied.append(kk)
            elif kk.startswith("input_proj.") or kk.startswith("blocks."):
                skipped.append(kk)
        model.tcn.load_state_dict(new_sd)
    else:
        raise ValueError("transfer implemented for tcn arch in M15 (encoder compatibility demonstrated in M12/M13)")
    return {"source_experiment": src_exp, "n_copied_tensors": len(copied), "n_skipped_tensors": len(skipped),
            "note": "TCN encoder (input_proj+blocks) only; classifier head discarded (different vocab); fine-tune all layers (no freeze in M15)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["dgi", "aprendo"])
    ap.add_argument("--arch", required=True, choices=["tcn", "bilstm", "cnnbilstm", "transformer"])
    ap.add_argument("--representation", default="bodyrel90", choices=["bodyrel90", "hands156", "velocity180", "face1092"])
    ap.add_argument("--loss", default="ce", choices=["ce", "focal", "weighted"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--vocab-min", type=int, default=3)
    ap.add_argument("--cv-fold", type=int, default=-1, help="0..2 grouped CV fold (dgi only); -1 = standard M14/M15 splits")
    ap.add_argument("--profile", default="standard", choices=list(PROFILES))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--scheduler", default="cosine", choices=["none", "cosine", "plateau"])
    ap.add_argument("--init-from", default=None, help="experiment id in M14 or M15 checkpoints (tcn only)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    exp = args.exp or f"m16_{args.dataset}_{args.arch}_{args.representation}_{args.profile}"
    run_dir = M15 / "runs" / exp
    ckpt_dir = M15 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    setup_log(f"train_{exp}")
    training = load_training_util()
    prep = prep_m15.prepare(args.dataset, vocab_min=args.vocab_min)
    face_ids_set = None
    if args.representation == "face1092":
        if args.dataset != "dgi":
            raise ValueError("face1092 cache built for DGI only in M16")
        zf = np.load(M16 / "features" / "dgi_hands_pose_face_usable.npz", allow_pickle=True)
        face_ids = list(zf["sample_ids"].astype(str)); Xface_all = np.asarray(zf["X"], dtype=np.float32)
        face_idx = {s: i for i, s in enumerate(face_ids)}
        face_ids_set = set(face_ids)
        X = np.zeros((len(prep["sample_ids"]), 32, 1092), dtype=np.float32)
        for row_i, sid in enumerate(prep["sample_ids"]):
            if sid in face_idx:
                X[row_i] = Xface_all[face_idx[sid]]
    elif args.representation == "hands156":
        ids156, Xall156 = prep_m15.load_features(args.dataset, "hands156")
        idx156 = {s: i for i, s in enumerate(ids156)}
        order = [idx156[s] for s in prep["sample_ids"]]
        X = np.asarray(Xall156[order], dtype=np.float32)
    else:
        _ids, X90 = prep_m15.load_features(args.dataset, "bodyrel90")
        idx90 = {s: i for i, s in enumerate(_ids)}
        X90s = np.asarray(X90[[idx90[s] for s in prep["sample_ids"]]], dtype=np.float32)
        if args.representation == "velocity180":
            D = np.zeros_like(X90s); D[:, 1:] = np.diff(X90s, axis=1)
            X = np.concatenate([X90s, D], axis=2).astype(np.float32)
        else:
            X = X90s
    labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]
    usable = prep["usable"].copy()
    if face_ids_set is not None:
        usable = np.array([bool(u and s in face_ids_set) for u, s in zip(usable, prep["sample_ids"])])
    if args.cv_fold >= 0:
        if args.dataset != "dgi":
            raise ValueError("cv-fold implemented for dgi (histories) in M16")
        import hashlib as _hl
        groups_map = prep["groups"]
        histories = sorted({groups_map[s] for s in prep["sample_ids"]})
        ranked = sorted(histories, key=lambda h: _hl.sha256(f"4242:{h}".encode()).hexdigest())
        fold_of = {h: (r % 3) for r, h in enumerate(ranked)}
        new_splits = []
        for sid in prep["sample_ids"]:
            f = fold_of[groups_map[sid]]
            new_splits.append("validation" if f == args.cv_fold else "train")
        splits = np.array(new_splits, dtype=object)
        tc_cv = Counter(l for l, s in zip(labels, splits) if s == "train" and l)
        vocab = sorted(c for c, n in tc_cv.items() if n >= args.vocab_min)
        vset = set(vocab)
        usable = np.array([bool(l in vset and l) for l in labels])
        if face_ids_set is not None:
            usable = np.array([bool(u and s in face_ids_set) for u, s in zip(usable, prep["sample_ids"])])
        print(f"CV fold {args.cv_fold}: vocab={len(vocab)} train_histories={sum(1 for h in histories if fold_of[h]!=args.cv_fold)} val_histories={sum(1 for h in histories if fold_of[h]==args.cv_fold)}", flush=True)
    c2i = {c: i for i, c in enumerate(vocab)}
    keep = [i for i in range(len(labels)) if usable[i]]
    tr_idx = [i for i in keep if splits[i] == "train"]
    flat = X[tr_idx].reshape(-1, X.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32); std = flat.std(axis=0).astype(np.float32)
    np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="train_usable")
    Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
    idx = {"train": tr_idx,
           "validation": [i for i in keep if splits[i] == "validation"],
           "test": [i for i in keep if splits[i] == "test"]}
    y = {k: np.array([c2i[labels[i]] for i in v], dtype=int) for k, v in idx.items()}
    Xd = {k: Xs[v] for k, v in idx.items()}
    print(f"{exp}: train={len(idx['train'])} val={len(idx['validation'])} test_res={len(idx['test'])} vocab={len(vocab)} repr={args.representation} dim={X.shape[-1]} aug={args.augment} bal={args.balanced} sched={args.scheduler}", flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(1)
    model = Model(args.arch, int(X.shape[-1]), len(vocab), dropout=0.25)
    transfer_info = None
    if args.init_from:
        src_root = M16 if (M16 / "checkpoints" / args.init_from).exists() else (M15DIR if (M15DIR / "checkpoints" / args.init_from).exists() else M14)
        transfer_info = transfer_encoder(model, args.init_from, src_root)
        print("TRANSFER", transfer_info, flush=True)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=(args.lr if args.lr is not None else prof["lr"]), weight_decay=5e-4)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=prof["epochs"])
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    class_weight_t = None
    if args.loss == "weighted":
        cc = Counter(y["train"].tolist())
        w = np.array([1.0 / np.sqrt(cc.get(i, 1)) for i in range(len(vocab))], dtype=np.float32)
        w = w / w.mean()
        class_weight_t = torch.from_numpy(w)
        loss_fn = nn.CrossEntropyLoss(weight=class_weight_t, label_smoothing=0.05)

    def focal_loss(logits, targets, gamma=1.0):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** gamma) * ce).mean()
    cfg = {"dataset": args.dataset, "branch": "LSP", "arch": args.arch, "representation": args.representation,
           "profile": prof, "seed": args.seed, "augment": bool(args.augment), "balanced": bool(args.balanced),
           "scheduler": args.scheduler, "init_from": args.init_from, "m15_transfer": transfer_info,
           "loss": args.loss, "cv_fold": args.cv_fold, "lr_override": args.lr,
           "vocab_min_train": args.vocab_min, "n_parameters": n_parameters, "device": "cpu"}
    write_json(ckpt_dir / "config.json", cfg)
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})

    def predict(split_name):
        model.eval(); outs = []
        with torch.no_grad():
            arr = Xd[split_name]
            for s in range(0, len(arr), 128):
                outs.append(model(torch.from_numpy(arr[s:s + 128])).cpu())
        return torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)

    # balanced sampling weights
    class_counts = Counter(y["train"].tolist())
    w_per_sample = np.array([1.0 / class_counts[int(v)] for v in y["train"]], dtype=np.float64)
    w_per_sample = w_per_sample / w_per_sample.sum()

    start_epoch = 1; best_f1 = -1.0; best_epoch = 0; patience_left = prof["patience"]; history = []
    t_begin = time.time()
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and "scheduler" in ck and ck["scheduler"] is not None:
            try:
                scheduler.load_state_dict(ck["scheduler"])
            except Exception:
                pass
        start_epoch = int(ck["epoch"]) + 1; best_f1 = float(ck["best_f1"]); best_epoch = int(ck["best_epoch"])
        history = list(ck.get("history", []))
        patience_left = prof["patience"] - (int(ck["epoch"]) - best_epoch)
        print(f"RESUMED epoch={ck['epoch']} best={best_epoch}", flush=True)

    def state(status, epoch, extra=None):
        payload = {"experiment": exp, "dataset": args.dataset, "branch": "LSP", "arch": args.arch,
                   "profile": args.profile, "representation": args.representation, "status": status,
                   "epoch": epoch, "epochs_total": prof["epochs"], "n_parameters": n_parameters, "device": "cpu",
                   "seed": args.seed, "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "elapsed_s": time.time() - t_begin, "started_at": getattr(state, "_t0", now_iso()),
                   "updated_at": now_iso(), "n_train": len(idx["train"]), "n_val": len(idx["validation"]), "error": None}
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
            print("STOP flag: exiting gracefully", flush=True); stopped = True; break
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
            xb = torch.from_numpy(Xtr[part].copy()); yb = torch.from_numpy(ytr[part].astype(np.int64))
            if args.augment:
                arr = xb.numpy()
                arr = arr + aug_rng.normal(0, 0.05, arr.shape).astype(np.float32)
                for bi in range(len(arr)):
                    if aug_rng.random() < 0.5:
                        L = arr.shape[1]; span = int(aug_rng.integers(2, 6)); st = int(aug_rng.integers(0, max(1, L - span)))
                        arr[bi, st:st + span] = 0.0
                xb = torch.from_numpy(arr)
            optimizer.zero_grad()
            logits = model(xb)
            loss = focal_loss(logits, yb) if args.loss == "focal" else loss_fn(logits, yb)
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
        improved = vm["f1_macro"] > best_f1 + 1e-12
        if improved:
            best_f1 = float(vm["f1_macro"]); best_epoch = epoch; patience_left = prof["patience"]
            torch.save({"experiment": exp, "dataset": args.dataset, "branch": "LSP", "arch": args.arch, "kind": args.arch,
                        "feature": args.representation, "representation": args.representation,
                        "classes": vocab, "tokens": vocab, "n_classes": len(vocab), "n_features": int(X.shape[-1]),
                        "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_test": 0,
                        "n_best_epoch": epoch, "n_best_val_macro_f1": best_f1, "n_seed": args.seed,
                        "n_parameters": n_parameters, "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED",
                        "n_scaler_fit": "train", "state_dict": model.state_dict(), "n_config": cfg, "m10_transfer": None,
                        "m15_transfer": transfer_info,
                        "metadata": {"split": "M14 grouped assignment reused", "selection": "validation macro-F1", "test_evaluated": False}},
                       ckpt_dir / "checkpoint_best.pt")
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
        if epoch == 1 or epoch % 10 == 0 or epoch == prof["epochs"]:
            print(f"{exp} epoch {epoch}/{prof['epochs']} loss={rec['train_loss']:.4f} val_f1={rec['val_macro_f1']:.4f} acc={rec['val_accuracy']:.4f} lr={rec['lr']:.2e} elapsed={time.time()-t_begin:.0f}s", flush=True)
        if patience_left <= 0:
            print(f"{exp} early stopping {epoch}", flush=True); break
    status = "stopped" if stopped else "completed"
    if (ckpt_dir / "checkpoint_best.pt").exists():
        best_ckpt = torch.load(ckpt_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["state_dict"])
        val_logits = predict("validation")
        vm, _cm, per = training.metric_bundle(y["validation"], val_logits.argmax(axis=1), vocab)
        metrics = {"experiment": exp, "dataset": args.dataset, "branch": "LSP", "arch": args.arch, "kind": args.arch,
                   "feature": args.representation, "representation": args.representation,
                   "n_classes": len(vocab), "n_features": int(X.shape[-1]),
                   "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_val": len(idx["validation"]), "n_test": 0,
                   "n_samples": len(idx["train"]) + len(idx["validation"]),
                   "n_epochs": prof["epochs"], "n_epochs_run": epoch, "n_best_epoch": best_epoch,
                   "n_best_val_macro_f1": best_f1, "accuracy": vm["accuracy"], "precision_macro": vm["precision_macro"],
                   "recall_macro": vm["recall_macro"], "f1_macro": vm["f1_macro"],
                   "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": args.seed,
                   "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": f"checkpoints/{exp}/scaler_train_only.npz",
                   "m15_transfer": transfer_info, "augment": bool(args.augment), "balanced": bool(args.balanced), "scheduler": args.scheduler,
                   "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "LSP",
                   "n_test_evaluated": False, "n_scaler_leakage": 0, "n_discard_original": 0,
                   "n_model_version": "M15", "n_version": "M15", "n_config": cfg, "n_state": "VALIDATED_CANDIDATE",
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
