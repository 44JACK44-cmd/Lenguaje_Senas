"""M18 Block A prep:
1) ASL_dynamic: dedup AVI by SHA256, extract MediaPipe keypoints from 32 evenly
   spaced frames per unique video -> bodyrel90 (32,90) cache + labels (class dir).
2) Parallel corpus (Aprendo): SRT_SENTENCE Spanish intervals x SRT_SIGN gloss cues
   inside -> pairs (gloss tokens Layer1, Spanish tokens train-vocab later).
3) Utilization manifest per dataset/task (incl. PUCP305 definitive exclusion).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m18_common import M18, ROOT, load_m15_prep, load_m6_data, load_preprocessing, load_srt_processor, setup_log, write_csv, write_json  # noqa: E402

ASL_DYN = ROOT / "data/raw/ASL_dynamic"


def sha256_of(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ascii_model():
    mf = ROOT / "models/mediapipe/holistic_landmarker.task"
    try:
        str(mf).encode("ascii")
        return mf
    except UnicodeEncodeError:
        p = Path(tempfile.gettempdir()) / "m18_holistic_landmarker.task"
        if not p.exists() or p.stat().st_size != mf.stat().st_size:
            shutil.copyfile(mf, p)
        return p


def extract_asl_dynamic():
    cache = M18 / "features" / "asl_dynamic_bodyrel90_32.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), [str(x) for x in z["labels"].astype(str)], np.asarray(z["X"])
    import cv2
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options

    videos = sorted(ASL_DYN.rglob("*.avi"))
    print(f"ASL_dynamic AVI videos: {len(videos)}", flush=True)
    # dedup by content hash
    seen = {}
    unique = []
    dupes = []
    for v in videos:
        h = sha256_of(v)
        cls = v.parent.name
        if h in seen:
            dupes.append({"path": str(v.relative_to(ROOT)), "duplicate_of": seen[h], "sha256": h})
            continue
        seen[h] = str(v.relative_to(ROOT))
        unique.append((v, cls, h))
    print(f"unique videos: {len(unique)} duplicates excluded: {len(dupes)}", flush=True)
    write_json(M18 / "results" / "asl_dynamic_duplicates.json", {"n_videos": len(videos), "n_unique": len(unique), "duplicates": dupes})
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(ascii_model())),
        running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=False, output_pose_segmentation_masks=False)
    landmarker = vision.HolisticLandmarker.create_from_options(options)
    preprocess = load_preprocessing()
    derive = load_m6_data().derive_bodyrel

    def pts(items, n):
        if items is None or len(items) != n:
            return np.zeros((n, 2), dtype=np.float32)
        a = np.asarray([[float(v.x), float(v.y)] for v in items], dtype=np.float32)
        return np.where(np.isfinite(a), a, 0.0).astype(np.float32)

    ids, labels, Xs, invalid = [], [], [], []
    global_ts = [0]  # landmarker requires monotonically increasing timestamps across the whole session
    try:
        for vi, (v, cls, h) in enumerate(unique):
            cap = cv2.VideoCapture(str(v))
            if not cap.isOpened():
                invalid.append({"path": str(v), "error": "cannot_open"})
                continue
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if total < 4:
                invalid.append({"path": str(v), "error": f"too_few_frames_{total}"})
                cap.release()
                continue
            wanted = set(int(x) for x in np.linspace(0, total - 1, 32).round().astype(int))
            L, R, P = [], [], []
            idx = -1; last_ts = -1
            frames_by_idx = {}
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                idx += 1
                if idx in wanted:
                    frames_by_idx[idx] = fr
            cap.release()
            for fi in sorted(frames_by_idx):
                fr = frames_by_idx[fi]
                hgt, wid = fr.shape[:2]
                if wid > 640:
                    fr = cv2.resize(fr, (640, int(hgt * 640 / wid)))
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                global_ts[0] += 33
                ts = global_ts[0]
                res = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb), ts)
                L.append(pts(getattr(res, "left_hand_landmarks", None), 21))
                R.append(pts(getattr(res, "right_hand_landmarks", None), 21))
                P.append(pts(getattr(res, "pose_landmarks", None), 33))
            if len(L) < 4:
                invalid.append({"path": str(v), "error": "too_few_extracted"})
                continue
            left = np.asarray(L); right = np.asarray(R); pose = np.asarray(P)
            lm = np.any(left != 0, axis=(1, 2)).astype(np.float32); rm = np.any(right != 0, axis=(1, 2)).astype(np.float32)
            sl, pl, sr, pr = preprocess.normalize_hands(left, right, lm, rm)
            T = len(left)
            X_pose = np.concatenate([sl.reshape(T, -1), pl, lm.reshape(T, 1), sr.reshape(T, -1), pr, rm.reshape(T, 1),
                                     pose.reshape(T, -1)], axis=1).astype(np.float32)
            # resample to 32 (M1 preprocessing.resample)
            sys.path.insert(0, str(ROOT / "src"))
            from preprocessing import resample
            X32 = resample(X_pose, 32)
            Xb, _vf = derive(X32[None, :, :])
            ids.append(f"ASL_dynamic::{cls}::{v.stem}")
            labels.append(cls)
            Xs.append(Xb[0].astype(np.float32))
            if (vi + 1) % 50 == 0:
                print(f"  asl_dynamic {vi+1}/{len(unique)} invalid={len(invalid)}", flush=True)
    finally:
        landmarker.close()
    X = np.stack(Xs) if Xs else np.zeros((0, 32, 90), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), labels=np.array(labels), X=X)
    print(f"ASL_dynamic cache {X.shape} invalid={len(invalid)}", flush=True)
    return ids, labels, X


def layer1(tok):
    t = (tok or "").upper().replace("_", " ")
    t = re.sub(r"[?!¿¡]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def build_parallel_corpus():
    parse_srt = load_srt_processor().parse_srt
    apr = ROOT / "data/downloads/LSP_Aprendo_En_Casa_2020"
    rows = []
    for src in ["ira_alegria", "proteinas_porcentajes"]:
        sign_cues = parse_srt(apr / f"extracted_SRT/SRT/SRT_SIGN/{src}.srt")
        sent_cues = parse_srt(apr / f"extracted_SRT/SRT/SRT_SENTENCE/{src}.srt")
        for si, sc in enumerate(sent_cues):
            inside = [c for c in sign_cues if c["start_s"] >= sc["start_s"] - 0.05 and c["end_s"] <= sc["end_s"] + 0.05]
            if len(inside) < 2:
                continue
            toks = [layer1(c["text_normalized"]) for c in inside]
            rows.append({
                "pair_id": f"APR_{src}_sent{si:03d}", "source_video": src,
                "start_s": round(sc["start_s"], 3), "end_s": round(sc["end_s"], 3),
                "spanish_original": sc["text_original"],
                "gloss_tokens_layer1": json.dumps(toks, ensure_ascii=False),
                "gloss_sequence_original": " ".join(c["text_original"] for c in inside),
                "n_glosses": len(toks), "alignment_status": "TECHNICAL_ALIGNMENT",
                "alignment_provenance": "SRT_SIGN cues inside SRT_SENTENCE interval (Aprendo SRT); boundaries not human-verified",
                "linguistic_validity": "UNVERIFIED_NO_HUMAN_REVIEW", "n_discard_original": 0,
            })
    # split by per-source chronological blocks 70/15/15 with guards in trainer; here assign provisional
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source_video"], []).append(r)
    for src, lst in by_src.items():
        n = len(lst)
        ntr = int(n * 0.7); nva = int(n * 0.15)
        for i, r in enumerate(lst):
            r["n_split"] = "train" if i < ntr else ("validation" if i < ntr + nva else "test")
    write_csv(M18 / "corpus" / "parallel_aprendo_sentences.csv", rows)
    print(f"parallel pairs: {len(rows)} by_split={dict(Counter(r['n_split'] for r in rows))}", flush=True)
    return rows


def utilization_manifest(asl_stats, parallel_rows):
    prep15 = load_m15_prep()
    rows = []
    for name in ["dgi", "aprendo"]:
        p = prep15.prepare(name, vocab_min=3)
        rows.append({"dataset": name, "branch": "LSP", "task_isolated": int(p["usable"].sum()),
                     "task_continuous_sequences": "M12 corpus (see M12)" if name else "",
                     "total_records": p["stats"]["n_total_records"], "notes": "isolated usable vocab>=3 pools (M15 prep reused)"})
    rows.append({"dataset": "PUCP305", "branch": "LSP", "task_isolated": 0, "task_continuous_sequences": 0,
                 "total_records": 0, "notes": "DEFINITIVELY EXCLUDED: corrupt/truncated ZIP, checksum+size mismatch (recomputed M14); no partial use"})
    rows.append({"dataset": "LSP_Sesiones", "branch": "LSP", "task_isolated": 0, "task_continuous_sequences": 0,
                 "total_records": 4, "notes": "4 videos unlabeled: SSL candidate pool only (frames/keypoints without labels), no supervised use"})
    rows.append({"dataset": "FAHXZY", "branch": "LSP", "task_isolated": 0, "task_continuous_sequences": 0,
                 "total_records": 38, "notes": "derived from PUCP305, provenance/uniqueness not verified -> not counted independent, not trained"})
    rows.append({"dataset": "SignAlphaSet", "branch": "ASL", "task_isolated": 26000, "task_continuous_sequences": 0,
                 "total_records": 26000, "notes": "frozen M14 CNN (no retrain in M18)"})
    rows.append({"dataset": "ASL_dynamic", "branch": "ASL", "task_isolated": asl_stats.get("n_unique_extracted", 0),
                 "task_continuous_sequences": 0, "total_records": asl_stats.get("n_videos", 0),
                 "notes": f"unique AVI by SHA256 after dedup; duplicates excluded {asl_stats.get('n_duplicates',0)}"})
    rows.append({"dataset": "Aprendo_parallel_sentences", "branch": "LSP", "task_isolated": 0,
                 "task_continuous_sequences": len(parallel_rows), "total_records": len(parallel_rows),
                 "notes": "SRT_SENTENCE Spanish x SRT_SIGN glosses inside interval (TECHNICAL_ALIGNMENT) for translation experiments"})
    write_csv(M18 / "manifests" / "utilization_manifest.csv", rows)
    return rows


def main():
    setup_log("prep_m18")
    ids, labels, X = extract_asl_dynamic()
    asl_stats = {"n_videos": len(list(ASL_DYN.rglob("*.avi"))), "n_unique_extracted": len(ids),
                 "n_duplicates": len(json.loads((M18 / "results" / "asl_dynamic_duplicates.json").read_text(encoding="utf-8"))["duplicates"]) if (M18 / "results" / "asl_dynamic_duplicates.json").exists() else 0}
    write_csv(M18 / "manifests" / "asl_dynamic_manifest.csv",
              [{"sample_id": s, "label_original": l, "n_discard_original": 0} for s, l in zip(ids, labels)])
    parallel = build_parallel_corpus()
    util = utilization_manifest(asl_stats, parallel)
    write_json(M18 / "results" / "prep_report.json", {"asl_dynamic": asl_stats, "n_parallel_pairs": len(parallel),
                                                     "n_parallel_by_split": dict(Counter(r["n_split"] for r in parallel))})
    print("PREP DONE", asl_stats, len(parallel), flush=True)


if __name__ == "__main__":
    main()
