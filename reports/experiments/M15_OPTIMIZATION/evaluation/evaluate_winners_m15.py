"""M15 winners: per dataset best validation macro-F1 among M15 candidates;
test evaluated ONCE per winner. Temperature scaling fitted on VALIDATION
logits only (grid search NLL); abstention threshold = median calibrated
validation confidence (predeclared rule). Coverage/accuracy-abstained
reported on test with that frozen threshold. Cross-corpus gloss compatibility:
exact uppercase-folded label intersection between DGI and Aprendo vocabularies
(reported; no labels merged for training except documented transfer runs).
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
from m15_common import M15, ROOT, load_training_util, setup_log, write_csv, write_json  # noqa: E402
import prep_m15  # noqa: E402
from train_m15 import Model  # noqa: E402


def load_features_for(prep, representation):
    if representation == "hands156":
        ids, Xall = prep_m15.load_features("dgi", "hands156")
        idx = {s: i for i, s in enumerate(ids)}
        return np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
    _ids, X90 = prep_m15.load_features(prep_dataset_name(prep), "bodyrel90")
    idx = {s: i for i, s in enumerate(_ids)}
    X = np.asarray(X90[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
    if representation == "velocity180":
        D = np.zeros_like(X); D[:, 1:] = np.diff(X, axis=1)
        X = np.concatenate([X, D], axis=2).astype(np.float32)
    return X


def prep_dataset_name(prep):
    return prep["_dataset_name"]


def main():
    setup_log("evaluate_winners_m15")
    training = load_training_util()
    candidates = []
    for mf in sorted((M15 / "checkpoints").glob("*/metrics.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        if m.get("n_state") == "VALIDATED_CANDIDATE":
            candidates.append(m)
    write_csv(M15 / "results" / "candidates_comparison.csv",
              [{"experiment": m["experiment"], "dataset": m["dataset"], "arch": m.get("arch"), "representation": m.get("representation"),
                "n_classes": m.get("n_classes"), "n_epochs_run": m.get("n_epochs_run"), "n_best_epoch": m.get("n_best_epoch"),
                "augment": m.get("augment"), "balanced": m.get("balanced"), "scheduler": m.get("scheduler"),
                "init_from": (m.get("m15_transfer") or {}).get("source_experiment") if isinstance(m.get("m15_transfer"), dict) else None,
                "val_accuracy": m.get("accuracy"), "val_f1_macro": m.get("f1_macro"), "n_parameters": m.get("n_parameters"),
                "n_duration_seconds": m.get("n_duration_seconds")} for m in candidates])
    # gloss compatibility (uppercase-folded exact intersection of vocabularies)
    vocabs = {}
    for name in ["dgi", "aprendo"]:
        vocabs[name] = json.loads((M15 / "manifests" / f"{name}_vocab.json").read_text(encoding="utf-8"))["tokens"]
    inter = sorted(set(v.upper() for v in vocabs["dgi"]) & set(v.upper() for v in vocabs["aprendo"]))
    compat = {"n_dgi_vocab": len(vocabs["dgi"]), "n_aprendo_vocab": len(vocabs["aprendo"]),
              "n_intersection_uppercase_folded_exact": len(inter), "intersection_examples": inter[:30],
              "note": "intersection by exact label after uppercase folding only; no semantic merging claimed; transfer experiments measured separately"}
    write_json(M15 / "results" / "gloss_compatibility.json", compat)
    print("compatibility", {k: compat[k] for k in ["n_dgi_vocab", "n_aprendo_vocab", "n_intersection_uppercase_folded_exact"]}, flush=True)

    report = {"datasets": {}}
    winners = {}
    for dataset in ["dgi", "aprendo"]:
        cands = [m for m in candidates if m["dataset"] == dataset]
        ranked = sorted(cands, key=lambda m: (-float(m.get("n_best_val_macro_f1") or -1), int(m.get("n_parameters") or 10 ** 18), m.get("experiment", "")))
        winner = ranked[0]
        exp = winner["experiment"]
        winners[dataset] = exp
        print(f"{dataset} WINNER {exp} val_f1={winner.get('n_best_val_macro_f1')}", flush=True)
        prep = prep_m15.prepare(dataset, vocab_min=3)
        prep["_dataset_name"] = dataset
        representation = winner.get("representation", "bodyrel90")
        X = load_features_for(prep, representation)
        labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]
        c2i = {c: i for i, c in enumerate(vocab)}
        sc = np.load(M15 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
        mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
        Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
        ck = torch.load(M15 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model = Model(winner["arch"], int(X.shape[-1]), len(vocab), dropout=0.25)
        model.load_state_dict(ck["state_dict"]); model.eval()

        def logits_for(split_name):
            idxs = [i for i in range(len(labels)) if splits[i] == split_name and prep["usable"][i]]
            outs = []
            with torch.no_grad():
                for s in range(0, len(idxs), 128):
                    outs.append(model(torch.from_numpy(Xs[idxs[s:s + 128]])).cpu())
            lg = torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)
            yv = np.array([c2i[labels[i]] for i in idxs], dtype=int)
            return lg, yv, idxs

        val_logits, y_val, _ = logits_for("validation")
        # temperature scaling on validation (grid search NLL)
        best_T, best_nll = 1.0, float("inf")
        for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
            z = val_logits / T
            p = np.exp(z - z.max(axis=1, keepdims=True)); p = p / p.sum(axis=1, keepdims=True)
            nll = -float(np.mean(np.log(p[np.arange(len(y_val)), y_val] + 1e-12)))
            if nll < best_nll:
                best_nll, best_T = nll, T
        def calibrated_probs(logits):
            z = logits / best_T
            p = np.exp(z - z.max(axis=1, keepdims=True))
            return p / p.sum(axis=1, keepdims=True)
        val_probs = calibrated_probs(val_logits)
        conf_thr = float(np.median(val_probs.max(axis=1))) if len(val_probs) else 0.0
        # ONE test evaluation
        t0 = time.perf_counter()
        test_logits, y_test, _ = logits_for("test")
        infer_s = time.perf_counter() - t0
        tm, cm, per = training.metric_bundle(y_test, test_logits.argmax(axis=1), vocab)
        test_probs = calibrated_probs(test_logits)
        conf = test_probs.max(axis=1)
        covered = conf >= conf_thr
        cov_acc = float(np.mean(test_logits.argmax(axis=1)[covered] == y_test[covered])) if covered.sum() else None
        test_report = {
            "dataset": dataset, "winner_experiment": exp, "arch": winner.get("arch"), "representation": representation,
            "selection_rule": "best validation macro-F1 among M15 candidates of this dataset (test not used)",
            "n_test_evaluated_once": True, "n_test": int(len(y_test)),
            "n_test_accuracy": tm["accuracy"], "n_test_precision_macro": tm["precision_macro"],
            "n_test_recall_macro": tm["recall_macro"], "n_test_f1_macro": tm["f1_macro"], "n_test_correct": int(tm["n_correct"]),
            "n_winner_val_macro_f1": winner.get("n_best_val_macro_f1"),
            "n_temperature_fitted_on_validation": float(best_T), "n_val_nll_at_temperature": float(best_nll),
            "n_abstention_threshold_calibrated_median_val_confidence": conf_thr,
            "n_test_coverage_at_threshold": float(covered.mean()) if len(covered) else 0.0,
            "n_test_accuracy_when_covered": cov_acc,
            "n_inference_ms_per_sample_test": (infer_s / max(1, len(y_test))) * 1000.0,
            "n_classes_recall_zero_test": int(sum(1 for r in per if float(r["recall"]) == 0.0)),
            "n_ranked_candidates": [{"experiment": m["experiment"], "arch": m.get("arch"), "representation": m.get("representation"),
                                    "val_f1": m.get("n_best_val_macro_f1"), "n_best_epoch": m.get("n_best_epoch")} for m in ranked],
            "n_parameters": winner.get("n_parameters"), "n_label_status": "PROVISIONAL_UNVERIFIED", "n_discard_original": 0,
        }
        write_json(M15 / "checkpoints" / exp / "test_evaluation.json", test_report)
        write_csv(M15 / "checkpoints" / exp / "per_class_metrics_test.csv", per)
        with open(M15 / "checkpoints" / exp / "confusion_matrix_test.csv", "w", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f); w.writerow(["label_original"] + vocab)
            for cls, row in zip(vocab, cm):
                w.writerow([cls] + row.tolist())
        report["datasets"][dataset] = test_report
        print(f"{dataset} TEST acc={tm['accuracy']:.4f} f1={tm['f1_macro']:.4f} T={best_T} thr={conf_thr:.3f} cov={covered.mean():.2f}", flush=True)
    write_json(M15 / "results" / "selection_report.json", {"winners": winners, "gloss_compatibility": compat, "datasets": report["datasets"]})
    print(json.dumps(winners, indent=2), flush=True)


if __name__ == "__main__":
    main()
