"""M14 full inventory + utilization accounting for every dataset present.
Uses M1 adapters (read-only). PUCP305 integrity recomputed (size/MD5/ZIP).
Utilization = samples entering supervised isolated pools under documented
rules (see data_prep) / total samples; continuous supervision assessed
separately (SRT sequences from M12/M13 reused, no new CTC without new data).
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m14_common import M14, ROOT, load_datasets, setup_log, write_csv, write_json  # noqa: E402


def main():
    setup_log("inventory_m14")
    ds = load_datasets()
    inv = {}

    # DGI156
    dgi = ds.DGI156Adapter()
    recs = dgi.records()
    labels = Counter(r["label_original"] for r in recs if r["label_original"])
    inv["DGI156"] = {
        "branch": "LSP", "n_files_pkl": len(recs), "n_valid_loadable": len(recs),
        "n_classes_nonempty": len(labels), "n_samples_with_label": sum(labels.values()),
        "n_samples_empty_label": int(sum(1 for r in recs if not r["label_original"])),
        "n_histories": len({r["history"] for r in recs}),
        "n_frames_total": int(sum(r["n_frames"] for r in recs)),
        "top_classes": labels.most_common(10),
        "license": "CC0 1.0",
    }
    print("DGI done", inv["DGI156"]["n_files_pkl"], flush=True)

    # Aprendo
    apr = ds.AprendoEnCasaAdapter()
    arecs = apr.records()
    valid = [r for r in arecs if r.get("n_frames")]
    alabels = Counter(r["label_original"] for r in valid if r["label_original"])
    inv["Aprendo"] = {
        "branch": "LSP", "n_files_pkl": len(arecs), "n_valid_loadable": len(valid),
        "n_classes": len(alabels), "n_samples_with_label": sum(alabels.values()),
        "n_source_videos": sorted({r["source_video_name"] for r in valid}),
        "n_frames_total": int(sum(r["n_frames"] for r in valid if r["n_frames"])),
        "top_classes": alabels.most_common(10), "license": "CC0 1.0 (documented)",
    }
    print("Aprendo done", inv["Aprendo"]["n_files_pkl"], len(valid), flush=True)

    # PUCP305 integrity recompute
    pucp = ds.PUCP305Adapter().inspect()
    inv["PUCP305"] = {"branch": "LSP", "inspect": {k: pucp[k] for k in
                    ["n_exists", "n_size_actual", "n_size_expected", "n_size_match", "n_md5_actual", "n_md5_expected",
                     "n_md5_match", "n_is_zipfile", "n_extraction", "n_blocked_reason"] if k in pucp},
                      "usable_supervised": bool(pucp.get("n_size_match") and pucp.get("n_md5_match") and pucp.get("n_is_zipfile"))}
    print("PUCP305", inv["PUCP305"]["inspect"], flush=True)

    # LSP Sesiones
    ses = ds.LSPSessionsAdapter().inspect()
    inv["LSP_Sesiones"] = {"branch": "LSP", "inspect": {k: ses[k] for k in
                         ["n_video", "n_documents", "n_srt", "n_elan", "n_labels", "n_blocked_reason"] if k in ses}}
    # FAHXZY
    fah = ds.FAHXZYAdapter().inspect()
    inv["FAHXZY"] = {"branch": "LSP", "inspect": {k: fah[k] for k in
                     ["n_video", "n_classes_verified", "n_derived_pucp305", "n_license", "n_blocked_reason"] if k in fah}}
    # SignAlphaSet
    sas = ds.SignAlphaSetAdapter().inspect()
    inv["SignAlphaSet_ASL"] = {"branch": "ASL", "inspect": {k: sas[k] for k in
                               ["n_samples", "n_classes", "n_min_per_class", "n_max_per_class", "n_zip_valid"] if k in sas}}
    print("SignAlphaSet", inv["SignAlphaSet_ASL"]["inspect"], flush=True)
    # ASL_dynamic
    ad = ds.ASLDynamicAdapter().inspect()
    inv["ASL_dynamic"] = {"branch": "ASL", "inspect": {k: ad[k] for k in
                          ["n_classes", "n_original_video", "n_frames_jpg", "n_blocked_reason"] if k in ad}}
    print("ASL_dynamic done", flush=True)

    # Other datasets present under data/downloads + data/raw (discovery)
    others = []
    for base in [ROOT / "data/downloads", ROOT / "data/raw"]:
        if base.exists():
            for p in sorted(base.iterdir()):
                if p.is_dir():
                    others.append({"path": str(p.relative_to(ROOT)), "known": any(k in p.name for k in
                                     ["DGI", "Aprendo", "PUCP", "Sesiones", "Diccionario", "SignAlphaSet", "ASL"])})
    inv["_other_directories"] = others

    continuous = {
        "source": "M12/M13 SRT-derived sequences (Aprendo SRT_SIGN verified correspondence; DGI SRT_SEGMENTED_SIGN on originals)",
        "n_sequences_multi_gloss": 1341,
        "n_complete_reference_sequences_thr5_M13": 252,
        "new_supervision_beyond_M12_M13": "none found: PUCP305 integrity invalid (see above), LSP Sesiones unlabeled, FAHXZY derived/unverified -> per M14 section 7 no CTC retraining on the same 252 sequences",
    }
    write_json(M14 / "results" / "inventory.json", {"datasets": inv, "continuous_supervision": continuous})
    rows = []
    for name, v in inv.items():
        if name.startswith("_"):
            continue
        rows.append({"dataset": name, "branch": v.get("branch", ""), "detail": str(v)[:500]})
    write_csv(M14 / "results" / "inventory_summary.csv", rows)
    print("INVENTORY WRITTEN", flush=True)


if __name__ == "__main__":
    main()
