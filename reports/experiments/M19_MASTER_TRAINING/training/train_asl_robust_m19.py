"""M19 fix: ASL letter CNN robust to live webcam crops.
Same architecture as M14 frozen CNN (compatible with unified loader), trained
with random square crops/scales/brightness on 96px images so loose webcam
hand crops match training distribution. Evaluated tight + loose-simulated.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m19_common import M14, M19, ROOT, setup_log, write_csv, write_json  # noqa: E402

EXP = "m19_asl_signalpha_cnn_robust"
EPOCHS = 20


def load_m14_aslcnn():
    spec = importlib.util.spec_from_file_location("m14_trainer_asl", M14 / "training" / "train_isolated_m14.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.AslCNN


def build_cache96():
    cache = M19 / "features" / "signalpha_96_u8.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), [str(x) for x in z["labels"].astype(str)], np.asarray(z["X"])
    spec = importlib.util.spec_from_file_location("m14_dataprep", M14 / "src" / "data_prep.py")
    dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)
    adapter = dp.load_datasets().SignAlphaSetAdapter()
    files = adapter.files()
    ids, labels, Xs = [], [], []
    for i, p in enumerate(files):
        raw = np.frombuffer(Path(p).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        Xs.append(cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA).astype(np.uint8))
        ids.append(f"SignAlphaSet::{p.parent.name}::{p.stem}"); labels.append(p.parent.name)
        if (i + 1) % 5000 == 0:
            print(f"  cache96 {i+1}/{len(files)}", flush=True)
    X = np.stack(Xs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), labels=np.array(labels), X=X)
    print(f"cache96 built {X.shape}", flush=True)
    return ids, labels, X


def loose_transform(img96, rng):
    """Simulate loose webcam crop: embed in larger canvas with offset+bg, center-crop, resize32."""
    canvas = np.full((160, 160), int(rng.integers(0, 80)), dtype=np.uint8)
    oy = int(rng.integers(0, 160 - 96 + 1)); ox = int(rng.integers(0, 160 - 96 + 1))
    canvas[oy:oy + 96, ox:ox + 96] = img96
    side = int(rng.integers(96, 161))
    cy = oy + 48 + int(rng.integers(-12, 13)); cx = ox + 48 + int(rng.integers(-12, 13))
    y0 = min(max(0, cy - side // 2), 160 - side); x0 = min(max(0, cx - side // 2), 160 - side)
    crop = canvas[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (32, 32)).astype(np.float32) / 255.0


def main():
    setup_log("train_asl_robust_m19")
    spec = importlib.util.spec_from_file_location("m14_dataprep2", M14 / "src" / "data_prep.py")
    dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)
    splits_map, _g, _recs = dp.split_assignments("asl_alpha")
    ids, labels, X96 = build_cache96()
    vocab = sorted(set(labels))
    c2i = {c: i for i, c in enumerate(vocab)}
    idx = {sp: [i for i, s in enumerate(ids) if splits_map.get(s) == sp] for sp in ["train", "validation", "test"]}
    y = {k: np.array([c2i[labels[i]] for i in v], dtype=int) for k, v in idx.items()}
    print({k: len(v) for k, v in idx.items()}, flush=True)
    AslCNN = load_m14_aslcnn()
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(2)
    model = AslCNN(len(vocab))
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    run_dir = M19 / "runs" / EXP; ckpt_dir = M19 / "checkpoints" / EXP
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)

    def tight_batch(idxs):
        return torch.from_numpy((np.stack([cv2.resize(X96[i], (32, 32)) for i in idxs]).astype(np.float32) / 255.0)[:, None])

    def evaluate(split_name, loose=False, seed=999):
        model.eval(); preds = []
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            for s in range(0, len(idx[split_name]), 256):
                part = idx[split_name][s:s + 256]
                if loose:
                    xb = torch.from_numpy(np.stack([loose_transform(X96[i], rng) for i in part])[:, None])
                else:
                    xb = tight_batch(part)
                preds.append(model(xb).cpu())
        return torch.cat(preds).numpy().argmax(axis=1)

    from m19_common import load_training_util
    training = load_training_util()
    best_f1 = -1.0; best_epoch = 0; best_state = None; history = []
    t_begin = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        perm = rng.permutation(len(idx["train"]))
        tot = 0.0; seen = 0
        for s in range(0, len(perm), 128):
            part = [idx["train"][j] for j in perm[s:s + 128]]
            xb_np = np.stack([loose_transform(X96[i], rng) for i in part]).astype(np.float32)
            xb_np = np.clip(xb_np * float(rng.uniform(0.85, 1.12)), 0, 1)
            xb = torch.from_numpy(xb_np[:, None]); yb = torch.from_numpy(y["train"][perm[s:s + 128]].astype(np.int64))
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss.item()) * len(part); seen += len(part)
        sched.step()
        vp = evaluate("validation", loose=False)
        vm, _cm, _per = training.metric_bundle(y["validation"], vp, vocab)
        vl = evaluate("validation", loose=True)
        vm_loose, _c2, _p2 = training.metric_bundle(y["validation"], vl, vocab)
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_loss": 0.0, "val_accuracy": vm["accuracy"],
               "val_macro_f1": vm["f1_macro"], "val_macro_f1_loose_sim": vm_loose["f1_macro"], "lr": float(opt.param_groups[0]["lr"])}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vm["f1_macro"] > best_f1 + 1e-12:
            best_f1 = float(vm["f1_macro"]); best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            # persist best immediately (survives interruption)
            torch.save({"experiment": EXP, "arch": "cnn", "kind": "cnn", "classes": vocab, "tokens": vocab,
                        "n_classes": len(vocab), "n_best_epoch": best_epoch, "n_best_val_macro_f1": best_f1,
                        "n_parameters": n_parameters, "n_label_verified": False, "state_dict": best_state},
                       ckpt_dir / "checkpoint_best.pt")
        payload = {"experiment": EXP, "dataset": "asl_alpha", "branch": "ASL", "arch": "cnn_robust", "profile": "standard",
                   "status": "training", "epoch": epoch, "epochs_total": EPOCHS, "n_parameters": n_parameters, "device": "cpu",
                   "seed": 4242, "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "elapsed_s": time.time() - t_begin,
                   "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_train": len(idx["train"]), "n_val": len(idx["validation"]),
                   "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
        print(f"robust epoch {epoch} val_tight_f1={vm['f1_macro']:.4f} val_loose_f1={vm_loose['f1_macro']:.4f}", flush=True)
    model.load_state_dict(best_state)
    # incumbent comparison on loose-sim test (same transform seed)
    rng_inc = np.random.default_rng(999)
    loose_test = np.stack([loose_transform(X96[i], rng_inc) for i in idx["test"]]).astype(np.float32)
    tight_test = np.stack([cv2.resize(X96[i], (32, 32)) for i in idx["test"]]).astype(np.float32) / 255.0
    def predict_arr(arr):
        model.eval(); outs = []
        with torch.no_grad():
            for s in range(0, len(arr), 256):
                outs.append(model(torch.from_numpy(arr[s:s + 256][:, None])).cpu())
        return torch.cat(outs).numpy().argmax(axis=1)
    tm_tight, _c, _p = training.metric_bundle(y["test"], predict_arr(tight_test), vocab)
    tm_loose, _c2, _p2 = training.metric_bundle(y["test"], predict_arr(loose_test), vocab)
    # incumbent M14 CNN on same loose test
    inc_ck = torch.load(M14 / "checkpoints" / "m14_asl_alpha_cnn_fast" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    inc = AslCNN(len(vocab)); inc.load_state_dict(inc_ck["state_dict"]); inc.eval()
    with torch.no_grad():
        outs = []
        for s in range(0, len(loose_test), 256):
            outs.append(inc(torch.from_numpy(loose_test[s:s + 256][:, None])).cpu())
    inc_pred = torch.cat(outs).numpy().argmax(axis=1)
    inc_m, _c3, _p3 = training.metric_bundle(y["test"], inc_pred, vocab)
    torch.save({"experiment": EXP, "arch": "cnn", "kind": "cnn", "classes": vocab, "tokens": vocab, "n_classes": len(vocab),
                "n_best_epoch": best_epoch, "n_best_val_macro_f1": best_f1, "n_parameters": n_parameters,
                "n_label_verified": False, "state_dict": model.state_dict()}, ckpt_dir / "checkpoint_best.pt")
    write_json(ckpt_dir / "vocab.json", {"tokens": vocab})
    metrics = {"experiment": EXP, "dataset": "asl_alpha", "branch": "ASL", "arch": "cnn", "kind": "cnn",
               "feature": "signalpha_gray32_augmented_crops", "n_classes": len(vocab), "n_features": 1,
               "n_train": len(idx["train"]), "n_validation": len(idx["validation"]), "n_val": len(idx["validation"]), "n_test": len(idx["test"]),
               "n_samples": len(idx["train"]) + len(idx["validation"]), "n_epochs": EPOCHS, "n_epochs_run": EPOCHS, "n_best_epoch": best_epoch,
               "n_best_val_macro_f1": best_f1, "accuracy": tm_tight["accuracy"], "f1_macro": tm_tight["f1_macro"],
               "n_test_tight_accuracy": tm_tight["accuracy"], "n_test_tight_f1_macro": tm_tight["f1_macro"],
               "n_test_loose_sim_accuracy": tm_loose["accuracy"], "n_test_loose_sim_f1_macro": tm_loose["f1_macro"],
               "n_incumbent_m14_test_loose_sim_f1_macro": inc_m["f1_macro"], "n_incumbent_m14_test_loose_sim_accuracy": inc_m["accuracy"],
               "n_test_evaluated_once_after_selection": True, "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters,
               "n_seed": 4242, "n_checkpoint": f"checkpoints/{EXP}/checkpoint_best.pt", "n_scaler": "fixed_/255",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "ASL",
               "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19",
               "n_config": {"epochs_max": EPOCHS, "batch": 128, "lr": 2e-3, "augment": "random_square_crop_bg_jitter"},
               "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation; test once (tight+loose-sim)"}
    write_json(ckpt_dir / "metrics.json", metrics)
    write_csv(ckpt_dir / "training_history.csv", history)
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"done robust best_val={best_f1:.4f} test_tight_f1={tm_tight['f1_macro']:.4f} test_loose_f1={tm_loose['f1_macro']:.4f} incumbent_loose_f1={inc_m['f1_macro']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
