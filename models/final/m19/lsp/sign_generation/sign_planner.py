"""M18 Block H: sign-generation planner over a library of existing dataset clips.
Given a gloss-token plan (e.g. ES->LSP translation output), retrieves existing
segmented clips per token from DGI156 (Videos.tar) and Aprendo segmented videos.
Clips carry provisional dataset labels (not human-validated LSP); concatenation
has hard cuts (no learned coarticulation/transitions) and is NOT presented as
natural signing. No avatar/pose-generation model is trained (no supervision).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m18_common import M18, ROOT, setup_log, write_json  # noqa: E402


def build_clip_index():
    index = defaultdict(list)
    # DGI segmented clips inside Videos.tar
    tar_path = ROOT / "data/downloads/LSP_PUCP_DGI156/recovered_E4_1/Videos.tar"
    with tarfile.open(tar_path, "r") as tf:
        for name in tf.getnames():
            if name.startswith("Videos/SEGMENTED_SIGN_ADJUSTED/") and name.endswith(".mp4"):
                stem = Path(name).stem
                label = stem.rsplit("_", 1)[0].upper() if "_" in stem else stem.upper()
                index[label].append({"source": "DGI156", "member": name})
    # Aprendo segmented clips on disk
    apr_seg = ROOT / "data/downloads/LSP_Aprendo_En_Casa_2020/extracted_Videos/Videos/SEGMENTED_SIGN"
    if apr_seg.exists():
        for p in sorted(apr_seg.rglob("*.mp4")):
            label = p.stem.rsplit("_", 1)[0].upper() if "_" in p.stem else p.stem.upper()
            index[label].append({"source": "Aprendo", "member": str(p.relative_to(ROOT))})
    return index


def plan(tokens, index):
    steps = []
    for i, tok in enumerate(tokens):
        key = re.sub(r"\s+", " ", (tok or "").upper().replace("_", " ")).strip()
        cands = index.get(key, [])
        # prefer Aprendo clips (full body framing in lessons) then DGI; deterministic
        cands_sorted = sorted(cands, key=lambda c: (0 if c["source"] == "Aprendo" else 1, c["member"]))
        steps.append({"position": i, "gloss_token": tok, "status": "FOUND" if cands_sorted else "MISSING",
                      "chosen_clip": cands_sorted[0] if cands_sorted else None,
                      "n_candidate_clips_total": len(cands_sorted),
                      "label_status": "PROVISIONAL_DATASET_LABEL_NOT_HUMAN_VALIDATED"})
    return {"tokens": list(tokens), "steps": steps,
            "n_found": int(sum(1 for s in steps if s["status"] == "FOUND")),
            "n_missing": int(sum(1 for s in steps if s["status"] == "MISSING")),
            "disclaimer": "hard cuts between clips; no learned transitions/coarticulation; clips are dataset segments with provisional labels, not validated LSP generation"}


def main():
    setup_log("sign_planner_m18")
    index = build_clip_index()
    print(f"clip index labels: {len(index)} total clips: {sum(len(v) for v in index.values())}", flush=True)
    # demo: plan for first 3 ES->LSP test hypotheses
    demos = []
    pred_csv = M18 / "checkpoints" / "m18_translate_es_to_lsp" / "test_predictions.csv"
    if pred_csv.exists():
        with open(pred_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))[:3]
        for r in rows:
            toks = r["hyp"].split() if r["hyp"] else []
            demos.append({"pair_id": r["pair_id"], "spanish_ref": r["ref"], "plan": plan(toks, index)})
    out = {"index_labels": len(index), "index_total_clips": int(sum(len(v) for v in index.values())),
           "demo_plans": demos, "generation_model_trained": False,
           "note": "planner/retrieval only; no pose-generation model trained (insufficient supervision)"}
    write_json(M18 / "results" / "sign_generation_plan_demo.json", out)
    # persist a compact index (label -> count + first clip) for downstream use
    slim = {k: {"n_clips": len(v), "first": sorted(v, key=lambda c: (0 if c["source"] == "Aprendo" else 1, c["member"]))[0]} for k, v in sorted(index.items())}
    write_json(M18 / "corpus" / "sign_clip_library_index.json", slim)
    print("planner done", flush=True)


if __name__ == "__main__":
    main()
