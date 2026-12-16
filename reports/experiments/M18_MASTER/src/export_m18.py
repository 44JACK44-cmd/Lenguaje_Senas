"""M18 export to models/final/<task>/ (additive; M17 dirs untouched)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m18_common import FINAL, M18, ROOT, setup_log, write_json  # noqa: E402


def sha256_of(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model(dest_rel, src_exp_dir_name, src_root_name="M18_MASTER", extra_files=None, note=""):
    src_root = ROOT / "reports/experiments" / src_root_name
    src = src_root / "checkpoints" / src_exp_dir_name
    dest = FINAL / dest_rel
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "checkpoint_best.pt", dest / "model.pt")
    metrics = json.loads((src / "metrics.json").read_text(encoding="utf-8")) if (src / "metrics.json").exists() else {}
    test_eval = json.loads((src / "test_evaluation.json").read_text(encoding="utf-8")) if (src / "test_evaluation.json").exists() else {}
    config = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8")) if (src / "vocab.json").exists() else {}
    write_json(dest / "config.json", {"source_experiment": src_exp_dir_name, "source_root": src_root_name,
                                      "source_config": config, "export_note": note})
    write_json(dest / "vocabulary.json", vocab)
    write_json(dest / "metrics.json", {"source_metrics": metrics, "source_test_evaluation_preserved": test_eval,
                                       "note": "test metrics from source phase; not re-tuned in export"})
    if (src / "scaler_train_only.npz").exists():
        shutil.copyfile(src / "scaler_train_only.npz", dest / "scaler_train_only.npz")
        scaler = {"type": "per_feature_mean_std_train_only", "file": "scaler_train_only.npz", "sha256": sha256_of(dest / "scaler_train_only.npz")}
    else:
        scaler = {"type": "none_token_sequences_or_per_corpus", "file": None}
    write_json(dest / "feature_schema.json", {"arch": metrics.get("arch"), "feature": metrics.get("feature"),
                                              "representation": metrics.get("representation"), "n_features": metrics.get("n_features"),
                                              "n_classes": metrics.get("n_classes")})
    write_json(dest / "preprocessing_config.json", {"steps": "see source phase preprocessing_config / trainer code", "source_experiment": src_exp_dir_name})
    meta = {"exported_model": dest_rel, "source_experiment": src_exp_dir_name, "source_root": src_root_name,
            "model_pt_sha256": sha256_of(dest / "model.pt"), "scaler": scaler,
            "frozen_at": datetime.now(timezone.utc).isoformat(), "label_status": "PROVISIONAL_UNVERIFIED",
            "human_verified": False, "n_discard_original": 0, "note": note}
    write_json(dest / "checkpoint_metadata.json", meta)
    write_json(dest / "dataset_manifest.json", {"source_experiment": src_exp_dir_name, "dataset": metrics.get("dataset")})
    for extra_src, extra_name in (extra_files or []):
        shutil.copyfile(extra_src, dest / extra_name)
    print(f"exported {dest_rel} sha={meta['model_pt_sha256'][:16]}", flush=True)
    return meta


def main():
    setup_log("export_m18")
    metas = {}
    metas["lsp/isolated/dgi156_sslinit"] = export_model("lsp/isolated/dgi156_sslinit", "m18_dgi_tcn_sslinit")
    metas["lsp/isolated/aprendo_sslinit"] = export_model("lsp/isolated/aprendo_sslinit", "m18_aprendo_tcn_sslinit")
    metas["lsp/continuous/tcn_ctc_sslinit"] = export_model("lsp/continuous/tcn_ctc_sslinit", "m18_cont_tcn_ctc_sslinit")
    metas["asl/continuous/asl_dynamic_tcn"] = export_model("asl/continuous/asl_dynamic_tcn", "m18_asl_dynamic_tcn")
    m_es = export_model("lsp/translation_to_spanish", "m18_translate_lsp_to_es", note="tiny parallel corpus (155 train pairs); experimental, not validated translation")
    metas["lsp/translation_to_spanish"] = m_es
    m_lsp = export_model("lsp/translation_to_lsp", "m18_translate_es_to_lsp", note="tiny parallel corpus; experimental gloss-plan generation, not validated LSP")
    metas["lsp/translation_to_lsp"] = m_lsp
    # linguistic + sign generation (code + index, no trained weights)
    ling = FINAL / "lsp" / "linguistic"; ling.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(M18 / "src" / "linguistic_representation.py", ling / "linguistic_representation.py")
    shutil.copyfile(M18 / "corpus" / "linguistic_representations.jsonl", ling / "linguistic_representations.jsonl")
    write_json(ling / "config.json", {"module": "structured_representation", "trained_grammar": False,
                                     "note": "observable structure only; linguistic decisions require LSP-competent validation"})
    gen = FINAL / "lsp" / "sign_generation"; gen.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(M18 / "src" / "sign_planner.py", gen / "sign_planner.py")
    shutil.copyfile(M18 / "corpus" / "sign_clip_library_index.json", gen / "sign_clip_library_index.json")
    shutil.copyfile(M18 / "results" / "sign_generation_plan_demo.json", gen / "sign_generation_plan_demo.json")
    write_json(gen / "config.json", {"module": "clip_retrieval_planner", "generation_model_trained": False,
                                     "note": "hard cuts between dataset clips; not validated LSP generation"})
    # regenerate global manifest (M17 entries unchanged hashes + new entries)
    lines = []
    for p in sorted(FINAL.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            lines.append(f"{sha256_of(p)}  {p.relative_to(FINAL).as_posix()}")
    (FINAL / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(M18 / "results" / "export_report.json", {"exported": {k: {"sha256": v["model_pt_sha256"]} for k, v in metas.items()},
                                                       "n_manifest_entries": len(lines)})
    print(f"export done manifest_entries={len(lines)}", flush=True)


if __name__ == "__main__":
    main()
