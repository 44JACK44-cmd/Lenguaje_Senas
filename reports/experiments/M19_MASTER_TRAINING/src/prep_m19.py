"""M19 Block A prep:
- FAHXZY: SHA256 per file (integrity), decode check, 32-frame keypoint extraction
  (SSL pool; filename gloss = PROVISIONAL candidate only, never supervised truth).
- LSP Sesiones: 3 MP4 (FLV = duplicate format of session2 part01, excluded),
  stride-3 extraction -> non-overlapping 32-frame windows (SSL pool only).
- Parallel v2 extra: Aprendo SRT_VOICE_PUNCTUATION sentences x SRT_SIGN inside,
  restricted to train time-range per source and de-duplicated vs v1 pairs.
- Utilization matrix dataset x task.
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
from m19_common import M18, M19, ROOT, load_m6_data, load_preprocessing, load_srt_processor, setup_log, write_csv, write_json  # noqa: E402

FAH = ROOT / "data/downloads/LSP_Diccionario_videos_prueba"
SES = ROOT / "data/downloads/LSP_Sesiones"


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
        p = Path(tempfile.gettempdir()) / "m19_holistic_landmarker.task"
        if not p.exists() or p.stat().st_size != mf.stat().st_size:
            shutil.copyfile(mf, p)
        return p


def make_landmarker():
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options
    opts = vision.HolisticLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(ascii_model())),
        running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=False, output_pose_segmentation_masks=False)
    return vision.HolisticLandmarker.create_from_options(opts)


def pts(items, n):
    if items is None or len(items) != n:
        return np.zeros((n, 2), dtype=np.float32)
    a = np.asarray([[float(v.x), float(v.y)] for v in items], dtype=np.float32)
    return np.where(np.isfinite(a), a, 0.0).astype(np.float32)


def assemble(left, right, pose):
    preprocess = load_preprocessing()
    derive = load_m6_data().derive_bodyrel
    lm = np.any(left != 0, axis=(1, 2)).astype(np.float32); rm = np.any(right != 0, axis=(1, 2)).astype(np.float32)
    sl, pl, sr, pr = preprocess.normalize_hands(left, right, lm, rm)
    T = len(left)
    X_pose = np.concatenate([sl.reshape(T, -1), pl, lm.reshape(T, 1), sr.reshape(T, -1), pr, rm.reshape(T, 1),
                             pose.reshape(T, -1)], axis=1).astype(np.float32)
    Xb, vf = derive(X_pose[None, :, :])
    return Xb[0], float(lm.mean()) if T else 0.0, float(rm.mean()) if T else 0.0


def extract_even32(video_path, landmarker, ts_counter):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    if total < 8 or not cap.isOpened():
        cap.release()
        return None
    wanted = set(int(x) for x in np.linspace(0, total - 1, 32).round().astype(int))
    frames = {}
    idx = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx in wanted:
            frames[idx] = fr
    cap.release()
    from mediapipe import Image, ImageFormat
    L, R, P = [], [], []
    for fi in sorted(frames):
        fr = frames[fi]
        h, w = fr.shape[:2]
        if w > 640:
            fr = cv2.resize(fr, (640, int(h * 640 / w)))
        ts_counter[0] += 33
        res = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), ts_counter[0])
        L.append(pts(getattr(res, "left_hand_landmarks", None), 21))
        R.append(pts(getattr(res, "right_hand_landmarks", None), 21))
        P.append(pts(getattr(res, "pose_landmarks", None), 33))
    if len(L) < 8:
        return None
    sys.path.insert(0, str(ROOT / "src"))
    from preprocessing import resample
    Xb, lf, rf = assemble(np.asarray(L), np.asarray(R), np.asarray(P))
    return resample(Xb, 32), lf, rf


def build_fahxzy(ts_counter, landmarker):
    cache = M19 / "features" / "fahxzy_bodyrel90_32.npz"
    rows = []
    vids = sorted(FAH.glob("*.mp4"))
    seen = {}
    entries = []
    for v in vids:
        h = sha256_of(v)
        m = re.match(r"^(.*?) - (.+?)_(\d+)\.mp4$", v.name)
        prefix_es = m.group(1) if m else ""
        stem_gloss = m.group(2) if m else ""
        dup = h in seen
        seen[h] = v.name
        entries.append({"path": str(v.relative_to(ROOT)), "sha256": h, "duplicate_of": seen[h] if dup else "",
                        "prefix_candidate_es": prefix_es, "stem_gloss_candidate": stem_gloss.upper(),
                        "label_status": "PROVISIONAL_FILENAME_CANDIDATE_NOT_VERIFIED",
                        "consistent_prefix_vs_stem": (prefix_es.upper() == stem_gloss.upper())})
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        ids = list(z["sample_ids"].astype(str)); labels = [str(x) for x in z["labels"].astype(str)]
        X = np.asarray(z["X"])
        print(f"FAHXZY cache exists {X.shape}", flush=True)
        return ids, labels, entries
    ids, labels, Xs = [], [], []
    for e in entries:
        if e["duplicate_of"]:
            continue
        out = extract_even32(ROOT / e["path"], landmarker, ts_counter)
        if out is None:
            continue
        x32, lf, rf = out
        ids.append(f"FAHXZY::{Path(e['path']).stem}")
        labels.append(e["stem_gloss_candidate"])
        Xs.append(x32.astype(np.float32))
    X = np.stack(Xs) if Xs else np.zeros((0, 32, 90), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), labels=np.array(labels), X=X)
    write_csv(M19 / "manifests" / "fahxzy_inventory.csv", entries)
    print(f"FAHXZY cache {X.shape} consistent_labels={sum(1 for e in entries if e['consistent_prefix_vs_stem'])}/38", flush=True)
    return ids, labels, entries


def build_sesiones(ts_counter, landmarker):
    cache = M19 / "features" / "sesiones_windows_bodyrel90.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["sample_ids"].astype(str)), np.asarray(z["X"])
    import cv2
    from mediapipe import Image, ImageFormat
    vids = [p for p in sorted(SES.glob("*.mp4")) if p.is_file()]
    all_windows, ids = [], []
    for v in vids:
        cap = cv2.VideoCapture(str(v))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
        L, R, P = [], [], []
        idx = -1
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            idx += 1
            if idx % 3 != 0:
                continue
            h, w = fr.shape[:2]
            if w > 640:
                fr = cv2.resize(fr, (640, int(h * 640 / w)))
            ts_counter[0] += 33
            res = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), ts_counter[0])
            L.append(pts(getattr(res, "left_hand_landmarks", None), 21))
            R.append(pts(getattr(res, "right_hand_landmarks", None), 21))
            P.append(pts(getattr(res, "pose_landmarks", None), 33))
        cap.release()
        if not L:
            continue
        Xb, _lf, _rf = assemble(np.asarray(L), np.asarray(R), np.asarray(P))
        nwin = len(Xb) // 32
        for k in range(nwin):
            ids.append(f"SESIONES::{v.stem[:40]}::w{k:03d}")
            all_windows.append(Xb[k * 32:(k + 1) * 32].astype(np.float32))
        print(f"sesiones {v.name}: extracted_frames={len(L)} windows={nwin}", flush=True)
    X = np.stack(all_windows) if all_windows else np.zeros((0, 32, 90), np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, sample_ids=np.array(ids), X=X)
    print(f"Sesiones windows cache {X.shape}", flush=True)
    return ids, X


def layer1(tok):
    t = (tok or "").upper().replace("_", " ")
    t = re.sub(r"[?!¿¡]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def build_parallel_extra():
    parse_srt = load_srt_processor().parse_srt
    apr = ROOT / "data/downloads/LSP_Aprendo_En_Casa_2020"
    existing = []
    import csv as _csv
    with open(M18 / "corpus" / "parallel_aprendo_sentences.csv", encoding="utf-8") as f:
        for r in _csv.DictReader(f):
            existing.append(r)
    # train time bound per source = max end_s among train v1 pairs
    bounds = {}
    for src in ["ira_alegria", "proteinas_porcentajes"]:
        tr = [float(r["end_s"]) for r in existing if r["source_video"] == src and r["n_split"] == "train"]
        bounds[src] = max(tr) if tr else 0.0
    exist_windows = {(r["source_video"], round(float(r["start_s"]) * 2) / 2) for r in existing}
    extra = []
    for src in ["ira_alegria", "proteinas_porcentajes"]:
        sign_cues = parse_srt(apr / f"extracted_SRT/SRT/SRT_SIGN/{src}.srt")
        voice = parse_srt(apr / f"extracted_SRT/SRT/SRT_VOICE_PUNCTUATION/{src}.srt")
        for vi, vc in enumerate(voice):
            if vc["end_s"] > bounds[src]:
                continue
            if (src, round(vc["start_s"] * 2) / 2) in exist_windows:
                continue
            inside = [c for c in sign_cues if c["start_s"] >= vc["start_s"] - 0.05 and c["end_s"] <= vc["end_s"] + 0.05]
            if len(inside) < 2:
                continue
            # overlap dedup vs existing v1 windows (IoU-ish by time overlap >50% of voice span)
            overlapped = False
            for r in existing:
                if r["source_video"] != src:
                    continue
                ov = max(0.0, min(vc["end_s"], float(r["end_s"])) - max(vc["start_s"], float(r["start_s"])))
                if ov > 0.5 * max(1e-9, vc["end_s"] - vc["start_s"]):
                    overlapped = True
                    break
            if overlapped:
                continue
            toks = [layer1(c["text_normalized"]) for c in inside]
            extra.append({"pair_id": f"APR_{src}_voice{vi:03d}", "source_video": src,
                          "start_s": round(vc["start_s"], 3), "end_s": round(vc["end_s"], 3),
                          "spanish_original": vc["text_original"],
                          "gloss_tokens_layer1": json.dumps(toks, ensure_ascii=False),
                          "gloss_sequence_original": " ".join(c["text_original"] for c in inside),
                          "n_glosses": len(toks), "n_split": "train",
                          "alignment_status": "TECHNICAL_ALIGNMENT",
                          "alignment_provenance": "SRT_VOICE_PUNCTUATION sentence x SRT_SIGN inside (voice timing; train-time-range only, dedup vs v1)",
                          "linguistic_validity": "UNVERIFIED_NO_HUMAN_REVIEW", "n_discard_original": 0})
    write_csv(M19 / "corpus" / "parallel_extra_voice_train.csv", extra)
    print(f"parallel extra voice pairs (train only): {len(extra)}", flush=True)
    return extra


def main():
    setup_log("prep_m19")
    ts_counter = [0]
    landmarker = make_landmarker()
    fah_ids, fah_labels, fah_entries = [], [], []
    ses_ids, ses_X = [], np.zeros((0, 32, 90), np.float32)
    try:
        fah_ids, fah_labels, fah_entries = build_fahxzy(ts_counter, landmarker)
        ses_ids, ses_X = build_sesiones(ts_counter, landmarker)
    finally:
        landmarker.close()
    extra = build_parallel_extra()
    # RP: utilization matrix rows
    z = np.load(M19 / "features" / "fahxzy_bodyrel90_32.npz", allow_pickle=True) if (M19 / "features" / "fahxzy_bodyrel90_32.npz").exists() else None
    util = [
        {"dataset": "DGI156", "branch": "LSP", "n_total": 3684, "n_integrity_ok": 3684, "n_duplicates": 0,
         "task_isolated": 2324, "task_continuous": 821, "task_ssl": 2161, "task_evaluation": 745,
         "motivo_exclusion": "vocab<3 train o etiqueta vacía (trazado en manifests M15)"},
        {"dataset": "Aprendo", "branch": "LSP", "n_total": 2281, "n_integrity_ok": 2281, "n_duplicates": 0,
         "task_isolated": 1478, "task_continuous": 520, "task_ssl": 1470, "task_evaluation": 567,
         "motivo_exclusion": "vocab<3 train o etiqueta vacía"},
        {"dataset": "PUCP305", "branch": "LSP", "n_total": 0, "n_integrity_ok": 0, "n_duplicates": 0,
         "task_isolated": 0, "task_continuous": 0, "task_ssl": 0, "task_evaluation": 0,
         "motivo_exclusion": "EXCLUSIÓN DEFINITIVA: ZIP corrupto/truncado, checksum/tamaño no coinciden (recomputado M14)"},
        {"dataset": "LSP_Sesiones", "branch": "LSP", "n_total": 3, "n_integrity_ok": 3, "n_duplicates": 1,
         "task_isolated": 0, "task_continuous": 0, "task_ssl": int(len(ses_ids)), "task_evaluation": 0,
         "motivo_exclusion": "sin etiquetas: solo SSL; FLV duplicado en formato del MP4 sesión 2 parte 01"},
        {"dataset": "FAHXZY", "branch": "LSP", "n_total": 38, "n_integrity_ok": 38, "n_duplicates": 0,
         "task_isolated": 0, "task_continuous": 0, "task_ssl": int(z["X"].shape[0]) if z is not None else 0, "task_evaluation": 0,
         "motivo_exclusion": "etiqueta de filename = candidata provisional no verificada (prefijo≠stem en varios); no supervisado, derivado de PUCP305"},
        {"dataset": "SignAlphaSet", "branch": "ASL", "n_total": 26000, "n_integrity_ok": 26000, "n_duplicates": 0,
         "task_isolated": 26000, "task_continuous": 0, "task_ssl": 0, "task_evaluation": 3900,
         "motivo_exclusion": "ninguna (congelado M17)"},
        {"dataset": "ASL_dynamic", "branch": "ASL", "n_total": 300, "n_integrity_ok": 297, "n_duplicates": 3,
         "task_isolated": 297, "task_continuous": 297, "task_ssl": 0, "task_evaluation": 62,
         "motivo_exclusion": "3 AVI duplicados por SHA256"},
        {"dataset": "Aprendo_parallel_SRT", "branch": "LSP", "n_total": 222, "n_integrity_ok": 222, "n_duplicates": 0,
         "task_isolated": 0, "task_continuous": 222, "task_ssl": 0, "task_evaluation": 67,
         "motivo_exclusion": f"pares extra voz (train) añadidos: {len(extra)}"},
    ]
    write_csv(M19 / "manifests" / "utilization_matrix.csv", util)
    write_json(M19 / "results" / "prep_report.json",
               {"fahxzy_extracted": int(z["X"].shape[0]) if z is not None else 0,
                "sesiones_windows": int(len(ses_ids)), "parallel_extra_voice": len(extra)})
    print("PREP M19 DONE", flush=True)


if __name__ == "__main__":
    main()
