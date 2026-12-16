"""M14 winner evaluation: per dataset, winner = best validation macro-F1 among
its M14 candidate runs; test evaluated ONCE per dataset winner (3 evaluations,
one per branch dataset; LSP and ASL kept fully separate). Also writes the
candidates comparison table for the report/dashboard history.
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
from m14_common import M14, ROOT, load_m5_tcn, load_training, setup_log, write_csv, write_json  # noqa: E402
import data_prep  # noqa: E402
from train_isolated_m14 import AslCNN, SeqClassifier  # noqa: E402


def load_model(exp, arch, dataset, vocab, n_features):
    d = M14 / "checkpoints" / exp
    ck = torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    if dataset == "asl_alpha":
        model = AslCNN(len(vocab))
    else:
        model = SeqClassifier(arch, int(n_features), len(vocab))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def main():
    setup_log("evaluate_winners_m14")
    training = load_training()
    candidates = []
    for mf in sorted((M14 / "checkpoints").glob("*/metrics.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("n_state") == "VALIDATED_CANDIDATE":
            candidates.append(m)
    write_csv(M14 / "results" / "candidates_comparison.csv",
              [{"experiment": m["experiment"], "dataset": m["dataset"], "branch": m.get("branch"), "arch": m.get("arch"),
                "n_classes": m.get("n_classes"), "n_epochs_run": m.get("n_epochs_run"), "n_best_epoch": m.get("n_best_epoch"),
                "val_accuracy": m.get("accuracy"), "val_f1_macro": m.get("f1_macro"), "n_parameters": m.get("n_parameters"),
                "n_duration_seconds": m.get("n_duration_seconds")} for m in candidates])
    report = {"datasets": {}}
    winners = {}
    for dataset in ["dgi", "aprendo", "asl_alpha"]:
        cands = [m for m in candidates if m["dataset"] == dataset]
        if not cands:
            print(f"{dataset}: no candidates", flush=True)
            continue
        ranked = sorted(cands, key=lambda m: (-float(m.get("n_best_val_macro_f1") or -1), int(m.get("n_parameters") or 10 ** 18), m.get("experiment", "")))
        winner = ranked[0]
        exp = winner["experiment"]
        winners[dataset] = exp
        print(f"{dataset} WINNER {exp} val_f1={winner.get('n_best_val_macro_f1')}", flush=True)
        prep = data_prep.prepare(dataset)
        X = np.asarray(prep["X"], dtype=np.float32)
        labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]
        c2i = {c: i for i, c in enumerate(vocab)}
        is_asl = dataset == "asl_alpha"
        if is_asl:
            mean = np.zeros((1,), np.float32); std = np.ones((1,), np.float32)
        else:
            sc = np.load(M14 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
            mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
        def scaled(idxs):
            Xi = X[idxs]
            return Xi if is_asl else ((Xi - mean) / (std + 1e-6)).astype(np.float32)
        test_idx = [i for i, (l, s) in enumerate(zip(labels, splits)) if s == "test" and l in c2i]
        model, _ck = load_model(exp, winner["arch"], dataset, vocab, X.shape[-1] if not is_asl else 1)
        t0 = time.perf_counter()
        preds = []
        with torch.no_grad():
            for s in range(0, len(test_idx), 128):
                xb = torch.from_numpy(scaled(test_idx[s:s + 128]))
                if is_asl:
                    xb = xb.unsqueeze(1)
                preds.append(model(xb).cpu())
        infer_s = time.perf_counter() - t0
        logits = torch.cat(preds).numpy() if preds else np.zeros((0, len(vocab)), np.float32)
        y_test = np.array([c2i[labels[i]] for i in test_idx], dtype=int)
        tm, cm, per = training.metric_bundle(y_test, logits.argmax(axis=1), vocab)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True)); probs = probs / probs.sum(axis=1, keepdims=True)
        test_report = {
            "dataset": dataset, "branch": winner.get("branch"), "winner_experiment": exp, "arch": winner.get("arch"),
            "selection_rule": "best validation macro-F1 among M14 candidates of this dataset (test not used)",
            "n_test_evaluated_once": True, "n_test": int(len(test_idx)),
            "n_test_accuracy": tm["accuracy"], "n_test_precision_macro": tm["precision_macro"],
            "n_test_recall_macro": tm["recall_macro"], "n_test_f1_macro": tm["f1_macro"],
            "n_test_correct": int(tm["n_correct"]),
            "n_winner_val_macro_f1": winner.get("n_best_val_macro_f1"), "n_winner_val_accuracy": winner.get("accuracy"),
            "n_parameters": winner.get("n_parameters"), "n_model_size": winner.get("n_model_size"),
            "n_inference_seconds_test": infer_s,
            "n_inference_ms_per_sample_test": (infer_s / max(1, len(test_idx))) * 1000.0,
            "n_mean_top1_confidence_uncalibrated": float(probs.max(axis=1).mean()) if len(probs) else 0.0,
            "n_classes_recall_zero_test": int(sum(1 for r in per if float(r["recall"]) == 0.0)),
            "n_ranked_candidates": [{"experiment": m["experiment"], "val_f1": m.get("n_best_val_macro_f1"), "val_accuracy": m.get("accuracy")} for m in ranked],
            "n_label_status": "PROVISIONAL_UNVERIFIED", "n_discard_original": 0,
        }
        write_json(M14 / "checkpoints" / exp / "test_evaluation.json", test_report)
        write_csv(M14 / "checkpoints" / exp / "per_class_metrics_test.csv", per)
        cm_path = M14 / "checkpoints" / exp / "confusion_matrix_test.csv"
        with open(cm_path, "w", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f)
            w.writerow(["label_original"] + vocab)
            for cls, row in zip(vocab, cm):
                w.writerow([cls] + row.tolist())
        report["datasets"][dataset] = test_report
        print(f"{dataset} TEST acc={tm['accuracy']:.4f} f1={tm['f1_macro']:.4f} n={len(test_idx)}", flush=True)
    write_json(M14 / "results" / "selection_report.json", {"winners": winners, "datasets": report["datasets"]})
    print(json.dumps(winners, indent=2), flush=True)


if __name__ == "__main__":
    main()
