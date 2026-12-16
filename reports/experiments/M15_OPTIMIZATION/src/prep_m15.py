"""M15 data prep: reuse M14 split assignments exactly; vocab >=3 in train
(maximize eligible samples vs M14 >=5); exact-duplicate detection across
splits (hash of rounded features) with cross-split copies excluded (leakage
prevention). Representations prepared on demand by the trainer from caches:
- DGI: bodyrel90 (M14 cache), hands_pose156 (M8 cache), velocity derived.
- Aprendo: bodyrel90 (M14 cache), velocity derived.
"""
from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m15_common import M14, M15, ROOT, load_m14_prep, setup_log, write_csv, write_json  # noqa: E402

M8 = ROOT / "reports/experiments/M8_AUTOMATED_LSP_REVIEW"


def load_features(name, representation):
    """Return (sample_ids, X) for representation in {bodyrel90, hands156, velocity180}."""
    if name == "dgi":
        if representation == "hands156":
            cache = M15 / "features" / "dgi_hands156_32.npz"
            if cache.exists():
                z = np.load(cache, allow_pickle=True)
                return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
            z = np.load(M8 / "features" / "dgi_all_hands_pose.npz", allow_pickle=True)
            ids = list(z["sample_ids"].astype(str)); X = np.asarray(z["X"], dtype=np.float32)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, sample_ids=np.array(ids), X=X)
            return ids, X
        # bodyrel90 (+velocity handled by trainer)
        z = np.load(M14 / "features" / "dgi_bodyrel90_32.npz", allow_pickle=True)
        return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
    if name == "aprendo":
        if representation == "hands156":
            raise ValueError("Aprendo hands156 cache not built in M14 (bodyrel90 only); use bodyrel90/velocity180")
        z = np.load(M14 / "features" / "aprendo_bodyrel90_32.npz", allow_pickle=True)
        return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
    raise ValueError(name)


def add_velocity(x):
    d = np.zeros_like(x)
    if len(x) > 1 or x.ndim == 3:
        d[:, 1:] = np.diff(x, axis=1) if x.ndim == 3 else 0
    if x.ndim == 3:
        return np.concatenate([x, d], axis=2).astype(np.float32)
    return np.concatenate([x, d], axis=1).astype(np.float32)


def prepare(name, vocab_min=3):
    prep14 = load_m14_prep()
    splits_map, groups_map, records = prep14.split_assignments(name)
    rec_by_id = {r["sample_id"]: r for r in records}
    ids90, X90 = load_features(name, "bodyrel90")
    id2idx = {s: i for i, s in enumerate(ids90)}
    sample_ids = [s for s in ids90 if s in splits_map]
    labels = [rec_by_id[s]["label_original"] if s in rec_by_id else "" for s in sample_ids]
    split_arr = np.array([splits_map[s] for s in sample_ids], dtype=object)
    train_labels = Counter(l for l, sp in zip(labels, split_arr) if sp == "train" and l)
    vocab = sorted(c for c, n in train_labels.items() if n >= vocab_min)
    vocab_set = set(vocab)
    # exact duplicate detection on bodyrel90 rounded features
    Xb = X90[[id2idx[s] for s in sample_ids]]
    hashes = []
    for i in range(len(sample_ids)):
        h = hashlib.sha256(np.round(Xb[i], 4).tobytes()).hexdigest()
        hashes.append(h)
    by_hash = {}
    for i, h in enumerate(hashes):
        by_hash.setdefault(h, []).append(i)
    dup_groups_cross = 0
    exclude_idx = set()
    for h, idxs in by_hash.items():
        if len(idxs) < 2:
            continue
        split_set = {split_arr[i] for i in idxs}
        if len(split_set) > 1:
            dup_groups_cross += 1
            # keep copies in the highest-priority split (train>validation>test), exclude others
            for sp in ["validation", "test"]:
                for i in idxs:
                    if split_arr[i] == sp:
                        exclude_idx.add(i)
    usable = np.array([bool(l in vocab_set and l) and i not in exclude_idx for i, l in enumerate(labels)])
    stats = {
        "n_total_records": len(records), "n_with_features": len(sample_ids),
        "n_vocab_ge3_train": len(vocab), "n_usable": int(usable.sum()),
        "utilization": float(usable.sum()) / max(1, len(records)),
        "n_by_split_usable": {sp: int(sum(1 for u, s in zip(usable, split_arr) if u and s == sp)) for sp in ["train", "validation", "test"]},
        "n_exact_duplicate_groups_cross_split": int(dup_groups_cross),
        "n_excluded_cross_split_duplicate_copies": int(len(exclude_idx)),
        "vocab_min_train": vocab_min,
    }
    man = []
    for i, sid in enumerate(sample_ids):
        man.append({"sample_id": sid, "label_original": labels[i], "n_split": str(split_arr[i]),
                    "group": groups_map.get(sid, ""), "in_vocab": bool(labels[i] in vocab_set),
                    "excluded_cross_split_duplicate": bool(i in exclude_idx), "usable": bool(usable[i]),
                    "n_discard_original": 0})
    (M15 / "manifests").mkdir(parents=True, exist_ok=True)
    write_csv(M15 / "manifests" / f"{name}_splits.csv", man)
    write_json(M15 / "manifests" / f"{name}_vocab.json", {"tokens": vocab, "rule": f">={vocab_min} in train split", "dataset": name})
    return {"sample_ids": sample_ids, "labels": labels, "splits": split_arr, "vocab": vocab,
            "usable": usable, "stats": stats, "groups": groups_map, "records": records}


def main():
    setup_log("prep_m15")
    report = {}
    for name in ["dgi", "aprendo"]:
        p = prepare(name)
        report[name] = p["stats"]
        print(name, p["stats"], flush=True)
    write_json(M15 / "results" / "prep_report.json", report)


if __name__ == "__main__":
    main()
