"""M16 winners: per corpus, best validation macro-F1 among eligible M16 runs
(vocab>=3 protocol, non-CV). Test evaluated ONCE per winner with temperature
calibration + abstention threshold fitted on validation only. CV folds and
vocab>=2 recovery run reported separately (not eligible for winner/test).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from m16_common import M15, M16, ROOT, load_m15_prep, load_training_util, setup_log, write_csv, write_json  # noqa: E402
from train_m16 import Model  # noqa: E402


def features_for(dataset, representation, prep):
    prep15 = load_m15_prep()
    if representation == "face1092":
        zf = np.load(M16 / "features" / "dgi_hands_pose_face_usable.npz", allow_pickle=True)
        fids = list(zf["sample_ids"].astype(str)); Xall = np.asarray(zf["X"], dtype=np.float32)
        fidx = {s: i for i, s in enumerate(fids)}
        X = np.zeros((len(prep["sample_ids"]), 32, 1092), dtype=np.float32)
        for ri, sid in enumerate(prep["sample_ids"]):
            if sid in fidx:
                X[ri] = Xall[fidx[sid]]
        return X
    if representation == "hands156":
        ids, Xall = prep15.load_features(dataset, "hands156")
        idx = {s: i for i, s in enumerate(ids)}
        return np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
    ids, X90 = prep15.load_features(dataset, "bodyrel90")
    idx = {s: i for i, s in enumerate(ids)}
    X = np.asarray(X90[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
    if representation == "velocity180":
        D = np.zeros_like(X); D[:, 1:] = np.diff(X, axis=1)
        X = np.concatenate([X, D], axis=2).astype(np.float32)
    return X


def main():
    setup_log("evaluate_winners_m16")
    training = load_training_util()
    prep15 = load_m15_prep()
    candidates = []
    for mf in sorted((M16 / "checkpoints").glob("*/metrics.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("n_state") == "VALIDATED_CANDIDATE":
            candidates.append(m)
    write_csv(M16 / "results" / "candidates_comparison.csv",
              [{"experiment": m["experiment"], "dataset": m["dataset"], "arch": m.get("arch"), "representation": m.get("representation"),
                "loss": (m.get("n_config") or {}).get("loss"), "vocab_min": (m.get("n_config") or {}).get("vocab_min_train"),
                "cv_fold": (m.get("n_config") or {}).get("cv_fold"), "n_classes": m.get("n_classes"),
                "n_epochs_run": m.get("n_epochs_run"), "n_best_epoch": m.get("n_best_epoch"),
                "val_accuracy": m.get("accuracy"), "val_f1_macro": m.get("f1_macro"), "n_parameters": m.get("n_parameters")} for m in candidates])
    eligible = [m for m in candidates if (m.get("n_config") or {}).get("vocab_min_train") == 3 and (m.get("n_config") or {}).get("cv_fold", -1) == -1 and m.get("dataset") in ("dgi", "aprendo")]
    report = {"datasets": {}}
    winners = {}
    for dataset in ["dgi", "aprendo"]:
        cands = [m for m in eligible if m["dataset"] == dataset]
        ranked = sorted(cands, key=lambda m: (-float(m.get("n_best_val_macro_f1") or -1), int(m.get("n_parameters") or 10 ** 18), m.get("experiment", "")))
        winner = ranked[0]
        exp = winner["experiment"]
        winners[dataset] = exp
        print(f"{dataset} WINNER {exp} val_f1={winner.get('n_best_val_macro_f1')}", flush=True)
        prep = prep15.prepare(dataset, vocab_min=3)
        representation = winner.get("representation", "bodyrel90")
        X = features_for(dataset, representation, prep)
        labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]
        c2i = {c: i for i, c in enumerate(vocab)}
        sc = np.load(M16 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
        mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
        Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
        ck = torch.load(M16 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model = Model(winner["arch"], int(X.shape[-1]), len(vocab), dropout=0.25)
        model.load_state_dict(ck["state_dict"]); model.eval()

        def logits_for(split_name):
            idxs = [i for i in range(len(labels)) if splits[i] == split_name and prep["usable"][i]]
            outs = []
            with torch.no_grad():
                for s in range(0, len(idxs), 128):
                    outs.append(model(torch.from_numpy(Xs[idxs[s:s + 128]])).cpu())
            lg = torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)
            return lg, np.array([c2i[labels[i]] for i in idxs], dtype=int), idxs

        val_logits, y_val, _ = logits_for("validation")
        best_T, best_nll = 1.0, float("inf")
        for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
            z = val_logits / T
            p = np.exp(z - z.max(axis=1, keepdims=True)); p = p / p.sum(axis=1, keepdims=True)
            nll = -float(np.mean(np.log(p[np.arange(len(y_val)), y_val] + 1e-12)))
            if nll < best_nll:
                best_nll, best_T = nll, T
        def calibrated(logits):
            z = logits / best_T
            p = np.exp(z - z.max(axis=1, keepdims=True))
            return p / p.sum(axis=1, keepdims=True)
        conf_thr = float(np.median(calibrated(val_logits).max(axis=1))) if len(val_logits) else 0.0
        t0 = time.perf_counter()
        test_logits, y_test, _ = logits_for("test")
        infer_s = time.perf_counter() - t0
        tm, cm, per = training.metric_bundle(y_test, test_logits.argmax(axis=1), vocab)
        conf = calibrated(test_logits).max(axis=1)
        covered = conf >= conf_thr
        cov_acc = float(np.mean(test_logits.argmax(axis=1)[covered] == y_test[covered])) if covered.sum() else None
        test_report = {
            "dataset": dataset, "winner_experiment": exp, "arch": winner.get("arch"), "representation": representation,
            "loss": (winner.get("n_config") or {}).get("loss"),
            "selection_rule": "best validation macro-F1 among eligible M16 runs (vocab>=3, non-CV); test not used",
            "n_test_evaluated_once": True, "n_test": int(len(y_test)),
            "n_test_accuracy": tm["accuracy"], "n_test_precision_macro": tm["precision_macro"],
            "n_test_recall_macro": tm["recall_macro"], "n_test_f1_macro": tm["f1_macro"], "n_test_correct": int(tm["n_correct"]),
            "n_winner_val_macro_f1": winner.get("n_best_val_macro_f1"),
            "n_temperature_fitted_on_validation": float(best_T),
            "n_abstention_threshold_calibrated_median_val_confidence": conf_thr,
            "n_test_coverage_at_threshold": float(covered.mean()) if len(covered) else 0.0,
            "n_test_accuracy_when_covered": cov_acc,
            "n_inference_ms_per_sample_test": (infer_s / max(1, len(y_test))) * 1000.0,
            "n_classes_recall_zero_test": int(sum(1 for r in per if float(r["recall"]) == 0.0)),
            "n_ranked_candidates": [{"experiment": m["experiment"], "val_f1": m.get("n_best_val_macro_f1")} for m in ranked],
            "n_parameters": winner.get("n_parameters"), "n_label_status": "PROVISIONAL_UNVERIFIED", "n_discard_original": 0,
        }
        write_json(M16 / "checkpoints" / exp / "test_evaluation.json", test_report)
        write_csv(M16 / "checkpoints" / exp / "per_class_metrics_test.csv", per)
        with open(M16 / "checkpoints" / exp / "confusion_matrix_test.csv", "w", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f); w.writerow(["label_original"] + vocab)
            for cls, row in zip(vocab, cm):
                w.writerow([cls] + row.tolist())
        report["datasets"][dataset] = test_report
        print(f"{dataset} TEST acc={tm['accuracy']:.4f} f1={tm['f1_macro']:.4f} T={best_T} cov={covered.mean():.2f}", flush=True)
    # CV summary separate
    cv = {m["experiment"]: m.get("n_best_val_macro_f1") for m in candidates if (m.get("n_config") or {}).get("cv_fold", -1) >= 0}
    write_json(M16 / "results" / "selection_report.json", {"winners": winners, "datasets": report["datasets"],
                                                          "cv_folds_val_f1": cv, "n_cv_mean_f1": float(np.mean(list(cv.values()))) if cv else None})
    print(json.dumps(winners, indent=2), flush=True)


if __name__ == "__main__":
    main()
