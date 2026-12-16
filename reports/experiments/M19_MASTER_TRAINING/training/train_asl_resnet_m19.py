"""M19 ASL branch: small ResNet on SignAlphaSet (all 26k images, stratified split
seed 4242 identical rule to M14 prep). Selection by validation; test once after.
Independent from LSP; no new LSP evidence."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m19_common import M14, M19, ROOT, load_training_util, setup_log, write_csv, write_json  # noqa: E402


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
                                 nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return torch.relu(self.net(x) + x)


class SmallResNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.b1 = Block(32); self.b2 = Block(32)
        self.down1 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.b3 = Block(64)
        self.down2 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU())
        self.b4 = Block(128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        x = self.stem(x); x = self.b2(self.b1(x)); x = self.down1(x); x = self.b3(x); x = self.down2(x); x = self.b4(x)
        return self.head(self.pool(x))


def main():
    setup_log("train_asl_resnet_m19")
    training = load_training_util()
    z = np.load(M14 / "features" / "signalpha_32gray_u8.npz", allow_pickle=True)
    ids = list(z["sample_ids"].astype(str)); labels_all = [str(x) for x in z["labels"].astype(str)]
    X = np.asarray(z["X"], dtype=np.float32) / 255.0
    vocab = sorted(set(labels_all))
    c2i = {c: i for i, c in enumerate(vocab)}
    rng = np.random.default_rng(4242)
    by_class = {}
    for i, l in enumerate(labels_all):
        by_class.setdefault(l, []).append(i)
    splits = np.array(["train"] * len(labels_all), dtype=object)
    for cls in sorted(by_class):
        idxs = by_class[cls]; perm = rng.permutation(len(idxs)); n = len(idxs)
        ntr = int(n * 0.7); nva = int(n * 0.15)
        for j, p in enumerate(perm):
            splits[idxs[p]] = "train" if j < ntr else ("validation" if j < ntr + nva else "test")
    idx = {sp: [i for i in range(len(labels_all)) if splits[i] == sp] for sp in ["train", "validation", "test"]}
    y = {k: np.array([c2i[labels_all[i]] for i in v], dtype=int) for k, v in idx.items()}
    print(f"train={len(idx['train'])} val={len(idx['validation'])} test={len(idx['test'])}", flush=True)
    exp = "m19_asl_signalpha_resnet"
    run_dir = M19 / "runs" / exp; ckpt_dir = M19 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(2)
    model = SmallResNet(len(vocab))
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def predict(split_name):
        model.eval(); outs = []
        with torch.no_grad():
            for s in range(0, len(idx[split_name]), 256):
                part = idx[split_name][s:s + 256]
                outs.append(model(torch.from_numpy(X[part][:, None, :, :])).cpu())
        return torch.cat(outs).numpy()

    best_f1 = -1.0; best_epoch = 0; best_state = None; history = []
    t_begin = time.time()
    patience_left = 6
    epoch = 0
    for epoch in range(1, 16):
        model.train()
        perm = np.random.default_rng(4242 + epoch).permutation(len(idx["train"]))
        tot = 0.0; seen = 0; correct = 0
        for s in range(0, len(perm), 128):
            part = [idx["train"][j] for j in perm[s:s + 128]]
            xb = torch.from_numpy(X[part][:, None, :, :]); yb = torch.from_numpy(y["train"][perm[s:s + 128]].astype(np.int64))
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss.item()) * len(part); seen += len(part)
            correct += int((logits.argmax(1).cpu().numpy() == yb.numpy()).sum())
        sched.step()
        vl = predict("validation")
        vm, _cm, _per = training.metric_bundle(y["validation"], vl.argmax(axis=1), vocab)
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "train_accuracy": correct / max(1, seen),
               "val_loss": 0.0, "val_accuracy": vm["accuracy"], "val_macro_f1": vm["f1_macro"], "lr": float(opt.param_groups[0]["lr"])}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vm["f1_macro"] > best_f1 + 1e-12:
            best_f1 = float(vm["f1_macro"]); best_epoch = epoch; patience_left = 6
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
        payload = {"experiment": exp, "dataset": "asl_alpha", "branch": "ASL", "arch": "resnet_small", "profile": "fast",
                   "status": "training", "epoch": epoch, "epochs_total": 15, "n_parameters": n_parameters, "device": "cpu",
                   "seed": 4242, "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "elapsed_s": time.time() - t_begin,
                   "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_train": len(idx["train"]), "n_val": len(idx["validation"]),
                   "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (15 - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
        print(f"resnet epoch {epoch} loss={rec['train_loss']:.4f} val_f1={vm['f1_macro']:.4f}", flush=True)
        if patience_left <= 0:
            break
    model.load_state_dict(best_state)
    torch.save({"experiment": exp, "arch": "resnet_small", "kind": "resnet_small", "classes": vocab, "tokens": vocab,
                "n_classes": len(vocab), "n_best_epoch": best_epoch, "n_best_val_macro_f1": best_f1, "n_parameters": n_parameters,
                "n_label_verified": False, "state_dict": model.state_dict()}, ckpt_dir / "checkpoint_best.pt")
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})
    # ONE test evaluation after selection
    tl = predict("test")
    tm, cm, per = training.metric_bundle(y["test"], tl.argmax(axis=1), vocab)
    metrics = {"experiment": exp, "dataset": "asl_alpha", "branch": "ASL", "arch": "resnet_small", "kind": "resnet_small",
               "feature": "signalpha_gray32", "n_classes": len(vocab), "n_features": 1,
               "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_val": len(idx["validation"]), "n_test": len(idx["test"]),
               "n_samples": len(idx["train"]) + len(idx["validation"]), "n_epochs": 15, "n_epochs_run": epoch, "n_best_epoch": best_epoch,
               "n_best_val_macro_f1": best_f1, "accuracy": tm["accuracy"], "precision_macro": tm["precision_macro"],
               "recall_macro": tm["recall_macro"], "f1_macro": tm["f1_macro"],
               "n_test_accuracy": tm["accuracy"], "n_test_f1_macro": tm["f1_macro"], "n_test_correct": int(tm["n_correct"]),
               "n_test_evaluated_once_after_selection": True,
               "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
               "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": "fixed_/255",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "ASL",
               "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19",
               "n_config": {"epochs_max": 15, "batch": 128, "lr": 2e-3}, "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation; test once"}
    write_json(ckpt_dir / "metrics.json", metrics)
    write_csv(ckpt_dir / "training_history.csv", history)
    write_csv(ckpt_dir / "per_class_metrics_test.csv", per)
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"done resnet best_val_f1={best_f1:.4f}@{best_epoch} TEST acc={tm['accuracy']:.4f} f1={tm['f1_macro']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
