"""M18 final evaluation (test ONCE per new M18 winner, selection by validation):
- isolated: m18_dgi_tcn_sslinit, m18_aprendo_tcn_sslinit, m18_asl_dynamic_tcn
- continuous: winner by val complete CER (tie-break filtered CER) between
  transformer_ctc and tcn_ctc_sslinit -> test complete (primary) + filtered.
Incumbent frozen M17 models are NOT re-evaluated (their M16 test results stand).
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
sys.path.insert(0, str(Path(r"G:\misProyectos\lenguaje de señas\reports\experiments\M16_SUPERVISION_QUALITY\training")))
from m18_common import M13, M15, M18, ROOT, load_m15_prep, load_training_util, read_csv_rows, setup_log, write_csv, write_json  # noqa: E402
from train_isolated_m18 import load_m16_model_cls  # noqa: E402
from train_continuous_m18 import TcnCTC, TransformerCTC, cer_of, greedy  # noqa: E402


def eval_isolated(exp, dataset_key, training):
    prep15 = load_m15_prep()
    metrics = json.loads((M18 / "checkpoints" / exp / "metrics.json").read_text(encoding="utf-8"))
    if dataset_key == "asl_dynamic":
        z = np.load(M18 / "features" / "asl_dynamic_bodyrel90_32.npz", allow_pickle=True)
        sample_ids = list(z["sample_ids"].astype(str)); labels = [str(x) for x in z["labels"].astype(str)]
        X = np.asarray(z["X"], dtype=np.float32)
        rng = np.random.default_rng(4242)
        by_class = {}
        for i, l in enumerate(labels):
            by_class.setdefault(l, []).append(i)
        splits = np.array(["train"] * len(labels), dtype=object)
        for cls in sorted(by_class):
            idxs = by_class[cls]; perm = rng.permutation(len(idxs)); n = len(idxs)
            ntr = int(n * 0.7); nva = int(n * 0.15)
            for j, p in enumerate(perm):
                splits[idxs[p]] = "train" if j < ntr else ("validation" if j < ntr + nva else "test")
        vocab = json.loads((M18 / "checkpoints" / exp / "vocab.json").read_text(encoding="utf-8"))["tokens"]
        c2i = {c: i for i, c in enumerate(vocab)}
        usable = np.array([l in c2i for l in labels])
    else:
        prep = prep15.prepare(dataset_key, vocab_min=3)
        _ids, Xall = prep15.load_features(dataset_key, "bodyrel90")
        idxmap = {s: i for i, s in enumerate(_ids)}
        X = np.asarray(Xall[[idxmap[s] for s in prep["sample_ids"]]], dtype=np.float32)
        sample_ids = prep["sample_ids"]; labels = prep["labels"]; splits = prep["splits"]; vocab = prep["vocab"]; usable = prep["usable"]
        c2i = {c: i for i, c in enumerate(vocab)}
    sc = np.load(M18 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
    mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
    Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
    ck = torch.load(M18 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    Model = load_m16_model_cls()
    model = Model(metrics["arch"], int(X.shape[-1]), len(vocab), dropout=0.25)
    model.load_state_dict(ck["state_dict"]); model.eval()

    def logits_for(split_name):
        idxs = [i for i in range(len(labels)) if splits[i] == split_name and usable[i]]
        outs = []
        with torch.no_grad():
            for s in range(0, len(idxs), 128):
                outs.append(model(torch.from_numpy(Xs[idxs[s:s + 128]])).cpu())
        lg = torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)
        return lg, np.array([c2i[labels[i]] for i in idxs], dtype=int)

    val_logits, y_val = logits_for("validation")
    best_T, best_nll = 1.0, float("inf")
    for T in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
        zz = val_logits / T
        p = np.exp(zz - zz.max(axis=1, keepdims=True)); p = p / p.sum(axis=1, keepdims=True)
        nll = -float(np.mean(np.log(p[np.arange(len(y_val)), y_val] + 1e-12)))
        if nll < best_nll:
            best_nll, best_T = nll, T
    def calib(lg):
        zz = lg / best_T
        p = np.exp(zz - zz.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)
    thr = float(np.median(calib(val_logits).max(axis=1))) if len(val_logits) else 0.0
    t0 = time.perf_counter()
    test_logits, y_test = logits_for("test")
    infer_s = time.perf_counter() - t0
    tm, cm, per = training.metric_bundle(y_test, test_logits.argmax(axis=1), vocab)
    conf = calib(test_logits).max(axis=1)
    covered = conf >= thr
    rep = {"experiment": exp, "dataset": dataset_key, "n_test_evaluated_once": True, "n_test": int(len(y_test)),
           "n_test_accuracy": tm["accuracy"], "n_test_precision_macro": tm["precision_macro"], "n_test_recall_macro": tm["recall_macro"],
           "n_test_f1_macro": tm["f1_macro"], "n_test_correct": int(tm["n_correct"]),
           "n_winner_val_macro_f1": metrics.get("n_best_val_macro_f1"), "n_temperature_fitted_on_validation": float(best_T),
           "n_abstention_threshold": thr, "n_test_coverage": float(covered.mean()) if len(covered) else 0.0,
           "n_test_accuracy_when_covered": float(np.mean(test_logits.argmax(axis=1)[covered] == y_test[covered])) if covered.sum() else None,
           "n_inference_ms_per_sample_test": (infer_s / max(1, len(y_test))) * 1000.0,
           "n_classes_recall_zero_test": int(sum(1 for r in per if float(r["recall"]) == 0.0))}
    write_json(M18 / "checkpoints" / exp / "test_evaluation.json", rep)
    write_csv(M18 / "checkpoints" / exp / "per_class_metrics_test.csv", per)
    print(f"{exp} TEST acc={tm['accuracy']:.4f} f1={tm['f1_macro']:.4f} n={len(y_test)}", flush=True)
    return rep


def eval_continuous(training):
    cand = []
    for mf in sorted((M18 / "checkpoints").glob("m18_cont_*/metrics.json")):
        cand.append(json.loads(mf.read_text(encoding="utf-8")))
    ranked = sorted(cand, key=lambda m: (float(m.get("n_best_val_token_cer_complete", 9e9)),
                                          float(m.get("val_token_cer_filtered_secondary_at_best", 9e9)), m.get("experiment", "")))
    winner = ranked[0]
    exp = winner["experiment"]
    print(f"continuous WINNER {exp} val_cer={winner.get('n_best_val_token_cer_complete')}", flush=True)
    rows = read_csv_rows(M13 / "manifests" / "sequence_pools.csv")
    vocab = json.loads((M13 / "manifests" / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    vocab_set = set(vocab)
    z = np.load(ROOT / "reports/experiments/M12_SEQUENTIAL_RECOVERY/features/m12_sequences_bodyrel90.npz", allow_pickle=True)
    feat = {str(s): np.asarray(x, dtype=np.float32) for s, x in zip(z["sample_ids"].astype(str), list(z["X"]))}
    sc = np.load(M18 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
    mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)

    def prep(split, mode):
        data = []
        for r in rows:
            if r["n_split"] != split or r["eligible_training_pool"] != "True":
                continue
            toks = json.loads(r["token_layer1_json"])
            if mode == "complete":
                if not all(t in vocab_set for t in toks):
                    continue
                kept = toks
            else:
                kept = [t for t in toks if t in vocab_set]
                if len(kept) < 2:
                    continue
            x = feat.get(r["sequence_id"])
            if x is None:
                continue
            data.append((r["sequence_id"], x, kept))
        return data

    def pad(seqs):
        mx = max(len(x) for x in seqs)
        X = np.zeros((len(seqs), mx, 90), dtype=np.float32); lens = []
        for i, x in enumerate(seqs):
            X[i, :len(x)] = ((x - mean) / (std + 1e-6)).astype(np.float32); lens.append(len(x))
        return torch.from_numpy(X), torch.tensor(lens, dtype=torch.long)

    kind = winner.get("kind")
    model = TransformerCTC(90, len(vocab) + 1) if kind == "transformer" else TcnCTC(90, len(vocab) + 1)
    ck = torch.load(M18 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"]); model.eval()

    def run(mode):
        data = prep("test", mode)
        refs, hyps = [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(data), 32):
                chunk = data[s:s + 32]
                Xb, lens = pad([c[1] for c in chunk])
                lg = model(Xb).cpu().numpy()
                for i, (_sid, _x, tgt) in enumerate(chunk):
                    hyp = [vocab[k - 1] for k in greedy(lg[i, :int(lens[i])]) if 1 <= k <= len(vocab)]
                    refs.append(list(tgt)); hyps.append(hyp)
        cer, exact = cer_of(refs, hyps)
        return {"cer": cer, "exact": exact, "n": len(data), "seconds": time.perf_counter() - t0, "refs": refs, "hyps": hyps}

    primary = run("complete")
    secondary = run("partial")
    rep = {"winner_experiment": exp, "kind": kind, "selection_rule": "best val complete CER, tie-break filtered CER",
           "n_test_complete": primary["n"], "n_test_token_cer_complete": primary["cer"], "n_test_exact_match_rate_complete": primary["exact"],
           "n_test_filtered_sequences_secondary": secondary["n"], "n_test_token_cer_filtered_secondary": secondary["cer"],
           "n_winner_val_cer_complete": winner.get("n_best_val_token_cer_complete"),
           "n_inference_seconds_test_complete": primary["seconds"]}
    write_json(M18 / "checkpoints" / exp / "test_evaluation.json", rep)
    write_csv(M18 / "checkpoints" / exp / "test_predictions_complete.csv",
              [{"sample_id": sid, "ref": " ".join(r), "hyp": " ".join(h)} for sid, r, h in zip([d[0] for d in prep("test", "complete")], primary["refs"], primary["hyps"])])
    print(f"continuous TEST complete CER={primary['cer']:.4f} exact={primary['exact']:.3f} n={primary['n']}", flush=True)
    return rep


def main():
    setup_log("evaluate_m18")
    training = load_training_util()
    report = {"isolated": {}, "continuous": None}
    for exp, dskey in [("m18_dgi_tcn_sslinit", "dgi"), ("m18_aprendo_tcn_sslinit", "aprendo"), ("m18_asl_dynamic_tcn", "asl_dynamic")]:
        if (M18 / "checkpoints" / exp / "metrics.json").exists():
            report["isolated"][dskey] = eval_isolated(exp, dskey, training)
    report["continuous"] = eval_continuous(training)
    write_json(M18 / "results" / "selection_report.json", report)
    print(json.dumps({"isolated": {k: v["n_test_f1_macro"] for k, v in report["isolated"].items()},
                      "continuous_cer": report["continuous"]["n_test_token_cer_complete"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
