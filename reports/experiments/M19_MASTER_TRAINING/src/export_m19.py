"""M19 export to models/final/m19/<task>/ (additive; M17/M18 untouched)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m19_common import FINAL, M18, M19, ROOT, setup_log, write_json  # noqa: E402

DESTROOT = FINAL / "m19"


def sha256_of(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model(dest_rel, src_exp, note=""):
    src = M19 / "checkpoints" / src_exp
    dest = DESTROOT / dest_rel
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "checkpoint_best.pt", dest / "model.pt")
    metrics = json.loads((src / "metrics.json").read_text(encoding="utf-8")) if (src / "metrics.json").exists() else {}
    test_eval = json.loads((src / "test_evaluation.json").read_text(encoding="utf-8")) if (src / "test_evaluation.json").exists() else {}
    config = json.loads((src / "config.json").read_text(encoding="utf-8")) if (src / "config.json").exists() else {}
    vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8")) if (src / "vocab.json").exists() else {}
    write_json(dest / "config.json", {"source_experiment": src_exp, "source_config": config, "export_note": note})
    write_json(dest / "vocabulary.json", vocab)
    write_json(dest / "metrics.json", {"source_metrics": metrics, "source_test_evaluation_preserved": test_eval,
                                       "note": "test metrics from source evaluation where present; not re-tuned in export"})
    if (src / "scaler_train_only.npz").exists():
        shutil.copyfile(src / "scaler_train_only.npz", dest / "scaler_train_only.npz")
        scaler = {"type": "per_feature_mean_std_train_only", "file": "scaler_train_only.npz", "sha256": sha256_of(dest / "scaler_train_only.npz")}
    else:
        scaler = {"type": "none_token_sequences_or_fixed", "file": None}
    write_json(dest / "feature_schema.json", {"arch": metrics.get("arch"), "feature": metrics.get("feature"),
                                              "representation": metrics.get("representation"), "n_features": metrics.get("n_features"),
                                              "n_classes": metrics.get("n_classes")})
    write_json(dest / "preprocessing_config.json", {"steps": "see source trainer preprocessing", "source_experiment": src_exp})
    meta = {"exported_model": dest_rel, "source_experiment": src_exp, "model_pt_sha256": sha256_of(dest / "model.pt"),
            "scaler": scaler, "frozen_at": datetime.now(timezone.utc).isoformat(),
            "label_status": "PROVISIONAL_UNVERIFIED", "human_verified": False, "n_discard_original": 0, "note": note}
    write_json(dest / "checkpoint_metadata.json", meta)
    write_json(dest / "dataset_manifest.json", {"source_experiment": src_exp, "dataset": metrics.get("dataset")})
    (dest / "INFERENCE.md").write_text(
        f"# Inferencia\nModelo: {src_exp}\nArquitectura: {metrics.get('arch')} · Representación: {metrics.get('representation') or metrics.get('feature')}\n"
        "Cargar con el trainer/inferencia de la fase origen (ver config.json: source_config).\n", encoding="utf-8")
    print(f"exported {dest_rel}", flush=True)
    return meta


def main():
    setup_log("export_m19")
    metas = {}
    metas["lsp/isolated/dgi156_temporalcnn"] = export_model("lsp/isolated/dgi156_temporalcnn", "m19_dgi_temporalcnn", "best M19 DGI val among new archs; incumbent frozen M17 remains final LSP")
    metas["lsp/isolated/aprendo_temporalcnn"] = export_model("lsp/isolated/aprendo_temporalcnn", "m19_aprendo_temporalcnn")
    metas["lsp/isolated/dgi156_contrastive"] = export_model("lsp/isolated/dgi156_contrastive", "m19_dgi_tcn_contrastive")
    metas["lsp/isolated/aprendo_contrastive"] = export_model("lsp/isolated/aprendo_contrastive", "m19_aprendo_tcn_contrastive")
    metas["lsp/continuous/seq2seq_attention"] = export_model("lsp/continuous/seq2seq_attention", "m19_cont_seq2seq_attention", "best M19 continuous by val CER (0.9355); test CER in metrics")
    metas["lsp/translation_to_spanish"] = export_model("lsp/translation_to_spanish", "m19_translate_lsp_to_es_transformer_expanded", "expanded-corpus transformer; experimental")
    metas["lsp/translation_to_lsp"] = export_model("lsp/translation_to_lsp", "m19_translate_es_to_lsp_bilstmattn", "BiLSTM-attention; experimental gloss sequences, not validated LSP")
    metas["lsp/sign_generation"] = export_model("lsp/sign_generation", "m19_generation_gru_pose", "conditional pose reconstruction model; NOT validated signing generation")
    metas["asl/isolated/signalpha_resnet"] = export_model("asl/isolated/signalpha_resnet", "m19_asl_signalpha_resnet")
    # linguistic module export (code + representations, no weights)
    ling = DESTROOT / "lsp" / "linguistic"; ling.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(M18 / "src" / "linguistic_representation.py", ling / "linguistic_representation.py")
    shutil.copyfile(M18 / "corpus" / "linguistic_representations.jsonl", ling / "linguistic_representations.jsonl")
    write_json(ling / "config.json", {"module": "structured_representation", "trained_grammar": False})
    gen = FINAL / "m19" / "lsp" / "sign_generation"
    shutil.copyfile(M18 / "src" / "sign_planner.py", gen / "sign_planner.py")
    shutil.copyfile(M18 / "corpus" / "sign_clip_library_index.json", gen / "sign_clip_library_index.json")
    shutil.copyfile(M18 / "results" / "sign_generation_plan_demo.json", gen / "sign_generation_plan_demo.json")
    # global manifest regenerate (all final entries)
    lines = []
    for p in sorted(FINAL.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            lines.append(f"{sha256_of(p)}  {p.relative_to(FINAL).as_posix()}")
    (FINAL / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(M19 / "results" / "export_report.json", {"exported": {k: v["model_pt_sha256"] for k, v in metas.items()}, "n_manifest_entries": len(lines)})
    print(f"export done entries={len(lines)}", flush=True)


if __name__ == "__main__":
    main()
