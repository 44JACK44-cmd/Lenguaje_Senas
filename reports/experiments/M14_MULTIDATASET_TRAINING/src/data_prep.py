"""M14 data preparation: feature caches + grouped splits + vocabularies.

DGI156: reuse M8 hands_pose cache (3684,32,156) -> bodyrel90 derived (M6).
Aprendo: build hands_pose (M1 feature_clip, 32 frames) per PKL -> bodyrel90.
SignAlphaSet (ASL branch): images -> 32x32 grayscale uint8 cache.
Splits: DGI by whole histories (sha256-ranked accumulation 15%/15%);
Aprendo train=proteinas_porcentajes, val/test=ira_alegria timestep blocks
(disjoint clips; source overlap val/test declared); SignAlphaSet stratified
random per class (no source metadata available - declared).
Vocabulary per dataset: labels with >=5 samples in TRAIN split.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m14_common import M12, M14, ROOT, load_datasets, load_features_eager, load_m6_data, setup_log, write_csv, write_json  # noqa: E402

M8 = ROOT / "reports/experiments/M8_AUTOMATED_LSP_REVIEW"


def dgi_features():
    cache = M14 / "features" / "dgi_bodyrel90_32.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
    z = np.load(M8 / "features" / "dgi_all_hands_pose.npz", allow_pickle=True)
    ids = list(z["sample_ids"].astype(str))
    X = np.asarray(z["X"], dtype=np.float32)
    derive = load_m6_data().derive_bodyrel
    Xb, vf = derive(X)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), X=Xb.astype(np.float32))
    print(f"DGI bodyrel cache built {Xb.shape} valid={vf:.4f}", flush=True)
    return ids, Xb.astype(np.float32)


def aprendo_features():
    cache = M14 / "features" / "aprendo_bodyrel90_32.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
    ds = load_datasets()
    adapter = ds.AprendoEnCasaAdapter()
    records = {r["sample_id"]: r for r in adapter.records()}
    features_mod = load_features_eager()
    derive = load_m6_data().derive_bodyrel
    ids, Xs, invalid = [], [], []
    files = adapter.files()
    print(f"Aprendo PKLs: {len(files)}", flush=True)
    # map file stem -> adapter record sample_id (records built from same files order)
    rec_list = adapter.records()
    by_path = {r["keypoint_path"]: r["sample_id"] for r in rec_list}
    for i, p in enumerate(files):
        rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        sid = by_path.get(rel) or f"LSP-Aprendo-En-Casa-2020::{p.parent.name}::{p.stem}"
        try:
            X_pose, _meta = features_mod.feature_clip(p, n_frames=32, mode="hands_pose")
            Xb, _vf = derive(X_pose[None, :, :])
            ids.append(sid)
            Xs.append(Xb[0])
        except Exception as exc:
            invalid.append({"sample_id": sid, "path": str(p), "error": str(exc)[:200]})
        if (i + 1) % 500 == 0:
            print(f"  aprendo features {i+1}/{len(files)} invalid={len(invalid)}", flush=True)
    X = np.stack(Xs).astype(np.float32) if Xs else np.zeros((0, 32, 90), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), X=X)
    write_json(M14 / "results" / "aprendo_feature_invalid.json", {"n_invalid": len(invalid), "invalid": invalid})
    print(f"Aprendo cache built {X.shape} invalid={len(invalid)}", flush=True)
    return ids, X


def asl_alpha_features():
    cache = M14 / "features" / "signalpha_32gray_u8.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), [str(x) for x in z["labels"].astype(str)], np.asarray(z["X"])
    import cv2
    ds = load_datasets()
    adapter = ds.SignAlphaSetAdapter()
    files = adapter.files()
    print(f"SignAlphaSet images: {len(files)}", flush=True)
    ids, labels, Xs = [], [], []
    for i, p in enumerate(files):
        raw = np.frombuffer(Path(p).read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        ids.append(f"SignAlphaSet::{p.parent.name}::{p.stem}")
        labels.append(p.parent.name)
        Xs.append(img.astype(np.uint8))
        if (i + 1) % 5000 == 0:
            print(f"  asl images {i+1}/{len(files)}", flush=True)
    X = np.stack(Xs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), labels=np.array(labels), X=X)
    print(f"SignAlphaSet cache built {X.shape}", flush=True)
    return ids, labels, X


def split_assignments(name):
    ds = load_datasets()
    if name == "dgi":
        records = ds.DGI156Adapter().records()
        hist_samples = Counter(r["history"] for r in records)
        ranked = sorted(hist_samples, key=lambda h: hashlib.sha256(f"4242:{h}".encode()).hexdigest())
        total = len(records)
        assign = {}
        phase = "test"; acc = 0; phase_thr = 0.15 * total
        for h in ranked:
            assign[h] = phase
            acc += hist_samples[h]
            if phase == "test" and acc >= phase_thr:
                phase = "validation"; acc = 0
            elif phase == "validation" and acc >= phase_thr:
                phase = "train"
        for h in ranked:
            assign.setdefault(h, "train")
        splits = {r["sample_id"]: assign[r["history"]] for r in records}
        groups = {r["sample_id"]: r["history"] for r in records}
        return splits, groups, records
    if name == "aprendo":
        adapter = ds.AprendoEnCasaAdapter()
        by_unique, _ = adapter.instance_map()
        records = adapter.records()
        ira = []
        for r in records:
            meta = by_unique.get(r["unique_name"], {})
            m = re.search(r"_(\d+)$", meta.get("timestep_vide_name", "") or "")
            r["timestep_idx"] = int(m.group(1)) if m else -1
            if r["source_video_name"] == "ira_alegria":
                ira.append(r)
        ira_sorted = sorted(ira, key=lambda r: r["timestep_idx"])
        cut = int(len(ira_sorted) * 0.7)
        val_ids = {r["sample_id"] for r in ira_sorted[:cut]}
        splits, groups = {}, {}
        for r in records:
            if r["source_video_name"] == "proteinas_porcentajes":
                splits[r["sample_id"]] = "train"
            elif r["source_video_name"] == "ira_alegria":
                splits[r["sample_id"]] = "validation" if r["sample_id"] in val_ids else "test"
            else:
                splits[r["sample_id"]] = "train"
            groups[r["sample_id"]] = r["source_video_name"]
        return splits, groups, records
    if name == "asl_alpha":
        adapter = ds.SignAlphaSetAdapter()
        records = adapter.records()
        rng = np.random.default_rng(4242)
        by_class = {}
        for r in records:
            by_class.setdefault(r["label_original"], []).append(r["sample_id"])
        splits, groups = {}, {}
        for cls in sorted(by_class):
            ids_sorted = sorted(by_class[cls])
            perm = rng.permutation(len(ids_sorted))
            n = len(ids_sorted)
            n_tr = int(n * 0.7); n_va = int(n * 0.15)
            for j, idx in enumerate(perm):
                sid = ids_sorted[idx]
                splits[sid] = "train" if j < n_tr else ("validation" if j < n_tr + n_va else "test")
                groups[sid] = cls
        return splits, groups, records
    raise ValueError(name)


def prepare(name):
    """Return dict with X (float32 scaled-ready raw), labels, splits, vocab, sample_ids, stats."""
    splits, groups, records = split_assignments(name)
    rec_by_id = {r["sample_id"]: r for r in records}
    label_by_id = {sid: rec_by_id[sid]["label_original"] for sid in rec_by_id}
    if name == "dgi":
        ids, Xall = dgi_features()
        id2idx = {s: i for i, s in enumerate(ids)}
        feat_ids = [s for s in ids if s in splits]
        X = Xall[[id2idx[s] for s in feat_ids]]
        sample_ids = feat_ids
        labels = [label_by_id.get(s, "") for s in sample_ids]
    elif name == "aprendo":
        ids, Xall = aprendo_features()
        id2idx = {s: i for i, s in enumerate(ids)}
        sample_ids = [s for s in ids if s in splits]
        X = Xall[[id2idx[s] for s in sample_ids]] if sample_ids else np.zeros((0, 32, 90), np.float32)
        labels = [label_by_id.get(s, "") for s in sample_ids]
    elif name == "asl_alpha":
        sample_ids, labels_all, Xall = asl_alpha_features()
        keep = [i for i, s in enumerate(sample_ids) if s in splits]
        # adapter records sample_ids format: SignAlphaSet::<cls>::<stem> - match cache ids
        sample_ids = [sample_ids[i] for i in keep]
        labels = [labels_all[i] for i in keep]
        X = Xall[keep].astype(np.float32) / 255.0
    else:
        raise ValueError(name)
    split_arr = np.array([splits[s] for s in sample_ids], dtype=object)
    # vocab: >=5 in train
    train_labels = Counter(l for l, sp in zip(labels, split_arr) if sp == "train" and l)
    vocab = sorted(c for c, n in train_labels.items() if n >= 5)
    vocab_set = set(vocab)
    usable = np.array([bool(l in vocab_set and l) for l in labels])
    stats = {
        "n_total_records_adapter": len(records),
        "n_with_features": int(len(sample_ids)),
        "n_samples_with_label": int(sum(1 for l in labels if l)),
        "n_vocab_ge5_train": len(vocab),
        "n_usable_in_vocab": int(usable.sum()),
        "utilization_usable_over_adapter_total": float(usable.sum()) / max(1, len(records)),
        "n_by_split_usable": {sp: int(sum(1 for u, s in zip(usable, split_arr) if u and s == sp)) for sp in ["train", "validation", "test"]},
        "n_by_split_all": {sp: int(sum(1 for s in split_arr if s == sp)) for sp in ["train", "validation", "test"]},
        "label_status": "PROVISIONAL_UNVERIFIED (no human-verified labels; original labels retained)",
    }
    # manifest
    man_rows = []
    for sid, lab, sp in zip(sample_ids, labels, split_arr):
        man_rows.append({"sample_id": sid, "label_original": lab, "n_split": sp,
                         "group": groups.get(sid, ""), "in_vocab": bool(lab in vocab_set), "n_discard_original": 0})
    (M14 / "manifests").mkdir(parents=True, exist_ok=True)
    write_csv(M14 / "manifests" / f"{name}_splits.csv", man_rows)
    write_json(M14 / "manifests" / f"{name}_vocab.json", {"tokens": vocab, "rule": ">=5 samples in train split", "dataset": name})
    return {"X": X, "labels": labels, "splits": split_arr, "sample_ids": sample_ids, "vocab": vocab, "stats": stats, "groups": groups}


def main():
    setup_log("data_prep_m14")
    report = {}
    for name in ["dgi", "aprendo", "asl_alpha"]:
        prep = prepare(name)
        report[name] = prep["stats"]
        print(name, prep["stats"], flush=True)
    write_json(M14 / "results" / "data_prep_report.json", report)


if __name__ == "__main__":
    main()
