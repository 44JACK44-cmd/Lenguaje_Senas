"""M16 supervision analysis + automatic prioritization (no human labels created).

Uses M15 candidate predictions on VALIDATION samples only (held-out histories;
test predictions are not used for analysis/selection here) plus in-sample
winner predictions explicitly flagged as biased diagnostics, centroid
outlier distances (train centroids, bodyrel90 pooled), presence quality.
Groups: A reliable / B needs review / C possible label inconsistency
(candidate only) / D technically invalid. Consensus != human validation.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m16_common import M15, M16, load_m15_prep, load_m15_trainer, setup_log, write_csv, write_json  # noqa: E402


def add_velocity_batch(X):
    D = np.zeros_like(X); D[:, 1:] = np.diff(X, axis=1)
    return np.concatenate([X, D], axis=2).astype(np.float32)


def predict_candidate(exp, metrics, prep, dataset, split_name):
    prep15 = load_m15_prep()
    representation = metrics.get("representation", "bodyrel90")
    if representation == "hands156":
        ids_all, Xall = prep15.load_features(dataset, "hands156")
        idx = {s: i for i, s in enumerate(ids_all)}
        X = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
    else:
        ids_all, Xall = prep15.load_features(dataset, "bodyrel90")
        idx = {s: i for i, s in enumerate(ids_all)}
        X = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
        if representation == "velocity180":
            X = add_velocity_batch(X)
    sc = np.load(M15 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
    mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
    Xs = ((X - mean) / (std + 1e-6)).astype(np.float32)
    vocab = list(json.loads((M15 / "manifests" / f"{dataset}_vocab.json").read_text(encoding="utf-8"))["tokens"])
    ck = torch.load(M15 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    Model = load_m15_trainer().Model
    model = Model(metrics["arch"], int(X.shape[-1]), len(vocab), dropout=0.25)
    model.load_state_dict(ck["state_dict"]); model.eval()
    sel = [i for i in range(len(prep["sample_ids"])) if prep["splits"][i] == split_name and prep["usable"][i]]
    outs = []
    with torch.no_grad():
        for s in range(0, len(sel), 128):
            outs.append(model(torch.from_numpy(Xs[sel[s:s + 128]])).cpu())
    logits = torch.cat(outs).numpy() if outs else np.zeros((0, len(vocab)), np.float32)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True)); probs = probs / probs.sum(axis=1, keepdims=True)
    return sel, logits.argmax(axis=1), probs, vocab


def main():
    setup_log("analysis_m16")
    prep15 = load_m15_prep()
    all_rows = []
    summary = {}
    for dataset in ["dgi", "aprendo"]:
        prep = prep15.prepare(dataset, vocab_min=3)
        labels = prep["labels"]; splits = prep["splits"]; ids = prep["sample_ids"]
        cands = []
        for mf in sorted((M15 / "checkpoints").glob("*/metrics.json")):
            m = json.loads(mf.read_text(encoding="utf-8"))
            if m.get("dataset") == dataset and m.get("n_state") == "VALIDATED_CANDIDATE":
                cands.append(m)
        winner = max(cands, key=lambda m: float(m.get("n_best_val_macro_f1") or -1))
        print(f"{dataset}: {len(cands)} M15 candidates, winner={winner['experiment']}", flush=True)
        # bodyrel90 features for presence + centroids
        _ids, X90all = prep15.load_features(dataset, "bodyrel90")
        idx90 = {s: i for i, s in enumerate(_ids)}
        X90 = np.asarray(X90all[[idx90[s] for s in ids]], dtype=np.float32)
        presence_l = X90[:, :, 44].mean(axis=1); presence_r = X90[:, :, 89].mean(axis=1)
        pooled = X90.mean(axis=1)
        # train centroids
        vocab = prep["vocab"]
        centroids = {}
        for c in vocab:
            rows_c = [i for i in range(len(ids)) if splits[i] == "train" and labels[i] == c and prep["usable"][i]]
            if rows_c:
                centroids[c] = pooled[rows_c].mean(axis=0)
        cent_classes = sorted(centroids)
        Cmat = np.stack([centroids[c] for c in cent_classes])
        # candidate predictions on validation
        val_sel = [i for i in range(len(ids)) if splits[i] == "validation" and prep["usable"][i]]
        cand_preds = {}  # exp -> {sample_idx: (pred_label, conf, entropy)}
        for m in cands:
            sel, pred_ids, probs, vocab_m = predict_candidate(m["experiment"], m, prep, dataset, "validation")
            ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
            cand_preds[m["experiment"]] = {sel[k]: (vocab_m[int(pred_ids[k])], float(probs[k].max()), float(ent[k])) for k in range(len(sel))}
        winner_exp = winner["experiment"]
        # per-class validation errors of winner + never predicted
        wvocab = json.loads((M15 / "manifests" / f"{dataset}_vocab.json").read_text(encoding="utf-8"))["tokens"]
        winner_val = cand_preds[winner_exp]
        per_class_err = Counter(); per_class_support = Counter(); predicted_set = set()
        for i in val_sel:
            lab = labels[i]
            per_class_support[lab] += 1
            pred_lab, _conf, _ent = winner_val.get(i, ("?", 0.0, 0.0))
            predicted_set.add(pred_lab)
            if pred_lab != lab:
                per_class_err[lab] += 1
        never_pred = sorted(set(per_class_support) - predicted_set)
        top_err_classes = [{"label": c, "support_val": per_class_support[c], "errors_val": per_class_err.get(c, 0)} for c, _ in per_class_err.most_common(15)]
        group_counts = Counter()
        for i in range(len(ids)):
            if splits[i] == "test":
                continue  # analysis pools train+val only (test reserved)
            lab = labels[i]
            pl, pr = float(presence_l[i]), float(presence_r[i])
            # centroid distances (usable classes only; else skip outlier logic)
            ratio = None; nearest_other = ""
            if lab in centroids:
                d = np.linalg.norm(Cmat - pooled[i], axis=1)
                own_pos = cent_classes.index(lab)
                own_d = float(d[own_pos])
                d2 = d.copy(); d2[own_pos] = np.inf
                j = int(np.argmin(d2)); nearest_other = cent_classes[j]
                ratio = own_d / max(1e-9, float(d2[j]))
            is_val = splits[i] == "validation"
            n_agree_label = 0; winner_pred = ""; winner_conf = 0.0; mean_ent = 0.0
            same_wrong = Counter()
            if is_val:
                for exp_c, mp in cand_preds.items():
                    if i in mp:
                        p_lab, p_conf, p_ent = mp[i]
                        mean_ent += p_ent
                        if p_lab == lab:
                            n_agree_label += 1
                        else:
                            same_wrong[p_lab] += 1
                        if exp_c == winner_exp:
                            winner_pred, winner_conf = p_lab, p_conf
                mean_ent = mean_ent / max(1, len(cand_preds))
            # grouping rules (documented, deterministic)
            if pl < 0.30 or pr < 0.30:
                grp, reason = "D", "technical_invalid_low_hand_presence"
            elif ratio is not None and ratio > 1.5:
                grp, reason = "C", f"centroid_outlier_own_vs_{nearest_other}_ratio{ratio:.2f}"
            elif is_val and same_wrong and max(same_wrong.values()) >= max(2, len(cand_preds) - 1) and winner_pred != lab:
                grp, reason = "C", f"model_consensus_other_label_{same_wrong.most_common(1)[0][0]}(not_human_verified)"
            elif is_val and winner_pred != lab:
                grp, reason = "B", "validation_error_needs_review"
            elif ratio is not None and ratio > 1.15:
                grp, reason = "B", "moderate_centroid_outlier"
            elif pl < 0.5 or pr < 0.5:
                grp, reason = "B", "reduced_hand_presence"
            else:
                grp, reason = "A", "technically_reliable_no_flags"
            group_counts[grp] += 1
            all_rows.append({"dataset": dataset, "sample_id": ids[i], "label_original": lab, "n_split": str(splits[i]),
                             "group": grp, "reason": reason, "presence_left": round(pl, 3), "presence_right": round(pr, 3),
                             "centroid_ratio_own_over_nearest_other": (round(float(ratio), 3) if ratio is not None else ""),
                             "nearest_other_class": nearest_other,
                             "n_models_agree_label_val": (n_agree_label if is_val else ""),
                             "winner_pred_val": winner_pred, "winner_conf_val": round(winner_conf, 4) if is_val else "",
                             "mean_entropy_val": round(float(mean_ent), 4) if is_val else "",
                             "in_sample_diagnostic_only": bool(splits[i] == "train"), "n_discard_original": 0})
        # recovery candidates: classes with 1-2 train samples (below M15 vocab>=3)
        train_counts = Counter(l for l, s in zip(labels, splits) if s == "train" and l)
        rec_classes = [{"label": c, "n_train": n} for c, n in sorted(train_counts.items()) if 1 <= n < 3]
        summary[dataset] = {
            "n_candidates_used": len(cands), "winner_m15": winner_exp,
            "group_counts_train_val": dict(group_counts),
            "top_error_classes_val_winner": top_err_classes,
            "never_predicted_on_val_winner": never_pred,
            "n_never_predicted_val": len(never_pred),
            "recovery_candidate_classes_train_1_to_2_samples": rec_classes,
            "n_recovery_candidate_classes": len(rec_classes),
            "n_recovery_candidate_samples_train": int(sum(r["n_train"] for r in rec_classes)),
        }
        print(dataset, "groups:", dict(group_counts), "never_pred:", len(never_pred), flush=True)
    (M16 / "corpus").mkdir(parents=True, exist_ok=True)
    write_csv(M16 / "corpus" / "prioritized_review.csv", all_rows)
    write_json(M16 / "results" / "supervision_analysis.json", summary)
    print(json.dumps({k: v["group_counts_train_val"] for k, v in summary.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
