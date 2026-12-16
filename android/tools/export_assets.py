"""Export frozen models (models/final) to ONNX + Android assets.
- LSP TCNs (M17 dgi156/aprendo) and ASL robust CNN (M19) -> ONNX (opset 17)
- scaler.json per model (mean/std/eps/temperature/threshold from frozen config)
- vocabulary txt per model
- sign clip library: shortest segmented clip per gloss (Aprendo preferred, then DGI tar)
- Spanish word -> gloss dictionary from parallel corpus co-occurrence (>=2 pairs)
Writes ONLY into android/app/src/main/assets/ (project-local, new files).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reports/experiments/M17_CLOSURE/src"))
from unified_inference import load_model  # noqa: E402

ASSETS = ROOT / "android/app/src/main/assets"
MODELS_OUT = ASSETS / "models"
SIGNS_OUT = ASSETS / "signs"


def export_onnx(frozen_dir: Path, out_name: str, dummy_shape):
    model = load_model(frozen_dir)
    m = model.model
    m.eval()
    dummy = torch.zeros(*dummy_shape, dtype=torch.float32)
    out_path = MODELS_OUT / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(m, dummy, str(out_path), input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    print(f"onnx {out_name} {out_path.stat().st_size/1e6:.2f} MB")
    # scaler/config json
    cfg = model.config
    entry = {"temperature": float(model.temperature), "threshold": model.abstention_threshold}
    if not model.is_asl:
        sc = np.load(frozen_dir / "scaler_train_only.npz", allow_pickle=True)
        entry["mean"] = np.asarray(sc["mean"]).reshape(-1).tolist()
        entry["std"] = np.asarray(sc["std"]).reshape(-1).tolist()
        entry["eps"] = float(sc["eps"].item()) if "eps" in sc.files else 1e-6
    (MODELS_OUT / out_name.replace(".onnx", "_config.json")).write_text(json.dumps(entry), encoding="utf-8")
    (MODELS_OUT / out_name.replace(".onnx", "_vocab.txt")).write_text("\n".join(model.get_vocabulary()), encoding="utf-8")
    return out_path


def build_sign_library():
    SIGNS_OUT.mkdir(parents=True, exist_ok=True)
    # candidate clips per gloss (upper label): choose smallest file
    candidates = defaultdict(list)  # gloss -> list of (size, source, locator)
    apr_seg = ROOT / "data/downloads/LSP_Aprendo_En_Casa_2020/extracted_Videos/Videos/SEGMENTED_SIGN"
    if apr_seg.exists():
        for p in apr_seg.rglob("*.mp4"):
            label = p.stem.rsplit("_", 1)[0].upper()
            candidates[label].append((p.stat().st_size, "aprendo", str(p)))
    tar_path = ROOT / "data/downloads/LSP_PUCP_DGI156/recovered_E4_1/Videos.tar"
    tar_members = {}
    with tarfile.open(tar_path, "r") as tf:
        for name in tf.getnames():
            if name.startswith("Videos/SEGMENTED_SIGN_ADJUSTED/") and name.endswith(".mp4"):
                label = Path(name).stem.rsplit("_", 1)[0].upper()
                info = tf.getmember(name)
                candidates[label].append((info.size, "dgi_tar", name))
                tar_members[name] = info
    chosen = {}
    total = 0
    for gloss, cands in candidates.items():
        cands.sort(key=lambda c: (0 if c[1] == "aprendo" else 1, c[0]))
        size, source, loc = cands[0]
        out_name = re.sub(r"[^A-ZÁÉÍÓÚÑ0-9]", "_", gloss) + ".mp4"
        dest = SIGNS_OUT / out_name
        if source == "aprendo":
            shutil.copyfile(loc, dest)
        else:
            with tarfile.open(tar_path, "r") as tf:
                dest.write_bytes(tf.extractfile(loc).read())
        chosen[gloss] = {"file": out_name, "source": source, "bytes": dest.stat().st_size}
        total += dest.stat().st_size
    print(f"sign library: {len(chosen)} glosses, {total/1e6:.1f} MB")
    return chosen


def build_dictionary():
    pairs = []
    for csv_path in [ROOT / "reports/experiments/M18_MASTER/corpus/parallel_aprendo_sentences.csv",
                     ROOT / "reports/experiments/M19_MASTER_TRAINING/corpus/parallel_extra_voice_train.csv"]:
        if not csv_path.exists():
            continue
        import csv as _csv
        with open(csv_path, encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                gloss = json.loads(r["gloss_tokens_layer1"])
                span = re.findall(r"[a-záéíóúñ0-9]+", r["spanish_original"].lower())
                if gloss and span:
                    pairs.append((span, gloss))
    word_gloss = defaultdict(Counter)
    word_count = Counter()
    for span, gloss in pairs:
        for w in set(span):
            word_count[w] += 1
            for g in gloss:
                word_gloss[w][g] += 1
    dictionary = {}
    for w, c in word_count.items():
        if c >= 2 and word_gloss[w]:
            dictionary[w] = word_gloss[w].most_common(1)[0][0]
    # greetings/words that may appear once but are in clip library: keep if gloss exists in library (checked by caller filter later)
    print(f"dictionary words (>=2 pairs): {len(dictionary)}")
    return dictionary


def main():
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    export_onnx(ROOT / "models/final/lsp/dgi156", "dgi156.onnx", (1, 32, 90))
    export_onnx(ROOT / "models/final/lsp/aprendo", "aprendo.onnx", (1, 32, 90))
    export_onnx(ROOT / "models/final/m19/asl/isolated/signalpha_cnn_robust", "asl_robust.onnx", (1, 1, 32, 32))
    # MediaPipe task file
    shutil.copyfile(ROOT / "models/mediapipe/holistic_landmarker.task", ASSETS / "holistic_landmarker.task")
    library = build_sign_library()
    dictionary = build_dictionary()
    # only keep dictionary entries whose gloss (upper, sanitized) has a clip file
    filtered = {}
    for w, g in dictionary.items():
        key = re.sub(r"[^A-ZÁÉÍÓÚÑ0-9]", "_", g.upper()) + ".mp4"
        if (SIGNS_OUT / key).exists():
            filtered[w] = g.upper()
    (ASSETS / "sign_dictionary.json").write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
    (ASSETS / "sign_library_index.json").write_text(json.dumps(library, indent=2, ensure_ascii=False)[:200000], encoding="utf-8")
    print("assets done; dictionary entries:", len(filtered))


if __name__ == "__main__":
    main()
