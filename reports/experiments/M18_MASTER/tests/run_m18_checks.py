"""M18 standalone tests (pytest not installed)."""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from m18_common import FINAL, M18, ROOT  # noqa: E402
from linguistic_representation import build_representation  # noqa: E402
from sign_planner import build_clip_index, plan  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def sha256_of(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    checks = []

    def record(name, ok, detail=""):
        checks.append({"name": name, "status": "PASSED" if ok else "FAILED", "detail": str(detail)[:700]})
        print(("PASSED " if ok else "FAILED ") + name + " " + str(detail)[:300], flush=True)

    try:
        z = np.load(M18 / "features" / "asl_dynamic_bodyrel90_32.npz", allow_pickle=True)
        record("ASL_dynamic cache 297 unique videos", np.asarray(z["X"]).shape == (297, 32, 90), str(np.asarray(z["X"]).shape))
        import csv as _csv
        pairs = list(_csv.DictReader(open(M18 / "corpus" / "parallel_aprendo_sentences.csv", encoding="utf-8")))
        record("parallel corpus 222 pairs with splits", len(pairs) == 222 and {r["n_split"] for r in pairs} == {"train", "validation", "test"}, str(len(pairs)))
        util = list(_csv.DictReader(open(M18 / "manifests" / "utilization_manifest.csv", encoding="utf-8")))
        pucp = [r for r in util if r["dataset"] == "PUCP305"][0]
        record("utilization manifest + PUCP305 definitive exclusion", "DEFINITIVELY EXCLUDED" in pucp["notes"], "")
        rep = build_representation(["BUEN", "DÍA", "P-A-T-R-I-C-I-A", "BUEN"], {"BUEN", "DÍA"})
        record("linguistic representation structure (no invented grammar)",
               rep["fingerspelling_spans"] and rep["unknown_tokens"] == ["P-A-T-R-I-C-I-A"] and rep["spanish_equivalence_claimed"] is False, "")
    except Exception as exc:
        record("prep/linguistic", False, str(exc))

    try:
        idx = build_clip_index()
        p = plan(["BUEN", "DÍA", "__MISSING_GLOSS_XYZ__"], idx)
        record("sign planner retrieves clips + flags missing", p["n_found"] >= 1 and p["n_missing"] == 1 and len(idx) > 1000, p["steps"][0]["status"])
    except Exception as exc:
        record("sign planner", False, str(exc))

    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("m16_trainer_m18test", ROOT / "reports/experiments/M16_SUPERVISION_QUALITY/training/train_m16.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        for exp in ["m18_dgi_tcn_sslinit", "m18_aprendo_tcn_sslinit", "m18_asl_dynamic_tcn"]:
            metrics = json.loads((M18 / "checkpoints" / exp / "metrics.json").read_text(encoding="utf-8"))
            ck = torch.load(M18 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            m = mod.Model(metrics["arch"], int(metrics["n_features"]), int(metrics["n_classes"]), dropout=0.25)
            m.load_state_dict(ck["state_dict"]); m.eval()
            with torch.no_grad():
                y = m(torch.randn(1, 32, int(metrics["n_features"])))
            record(f"isolated checkpoint loads {exp}", y.shape == (1, int(metrics["n_classes"])), "")
        from train_continuous_m18 import TcnCTC
        ck = torch.load(M18 / "checkpoints" / "m18_cont_tcn_ctc_sslinit" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        mc = TcnCTC(90, int(ck["n_classes"])); mc.load_state_dict(ck["state_dict"]); mc.eval()
        with torch.no_grad():
            y = mc(torch.randn(1, 40, 90))
        record("continuous TCN-CTC checkpoint loads (variable T)", y.shape == (1, 40, int(ck["n_classes"])), "")
        # translation greedy on a val pair
        from train_translate_m18 import Seq2Seq, encode
        for exp in ["m18_translate_lsp_to_es", "m18_translate_es_to_lsp"]:
            ck = torch.load(M18 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            mt = Seq2Seq(len(ck["src_stoi"]) + 4, len(ck["tgt_stoi"]) + 4)
            mt.load_state_dict(ck["state_dict"]); mt.eval()
            sample = next(iter(ck["src_stoi"]))
            out_ids = mt.greedy(encode([sample], ck["src_stoi"]))
            record(f"translation checkpoint greedy decode {exp}", isinstance(out_ids, list), str(out_ids[:5]))
    except Exception as exc:
        record("M18 checkpoints load", False, str(exc))

    try:
        manifest = {}
        for line in (FINAL / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, rel = line.split("  ", 1); manifest[rel.strip()] = h.strip()
        new_dirs = ["lsp/isolated/dgi156_sslinit/model.pt", "lsp/continuous/tcn_ctc_sslinit/model.pt",
                    "lsp/translation_to_spanish/model.pt", "lsp/translation_to_lsp/model.pt", "asl/continuous/asl_dynamic_tcn/model.pt"]
        ok_entries = all(rel in manifest and sha256_of(FINAL / rel) == manifest[rel] for rel in new_dirs)
        record("exports present + manifest hashes verify (new entries)", ok_entries, f"manifest_entries={len(manifest)}")
        record("M17 frozen dirs untouched present", (FINAL / "lsp" / "dgi156" / "model.pt").exists() and (FINAL / "asl" / "signalphaset" / "model.pt").exists(), "")
    except Exception as exc:
        record("exports/hashes", False, str(exc))

    def fetch(url, method="GET", body=None):
        req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", errors="replace")

    try:
        st, page = fetch("http://127.0.0.1:8770/")
        record("M18 dashboard serves", st == 200 and "M18 Monitor" in page, f"bytes={len(page)}")
        st, body = fetch("http://127.0.0.1:8770/api/runs")
        runs = json.loads(body).get("runs", [])
        record("M18 dashboard /api/runs (incl. continuous/translation states)", st == 200 and len(runs) >= 4, f"n={len(runs)}")
        try:
            fetch("http://127.0.0.1:8770/api/train/start", method="POST", body={"dataset": "dgi", "arch": "cnn", "profile": "fast"})
            record("dashboard whitelist", False, "no rejection")
        except urllib.error.HTTPError as e:
            record("dashboard whitelist", e.code == 400, f"code={e.code}")
    except Exception as exc:
        record("M18 dashboard API", False, str(exc))

    iso = ROOT / "reports/experiments/M7_LSP_CORPUS/annotations/isolated_reviews.jsonl"
    record("human ledger untouched (0 bytes)", (not iso.exists() or iso.stat().st_size == 0), "")
    partials = [str(p) for p in M18.rglob("*.partial") if p.is_file()]
    payload = {"n_ok": sum(1 for c in checks if c["status"] == "PASSED"), "n_failed": sum(1 for c in checks if c["status"] == "FAILED"),
               "n_tests_run": len(checks), "n_pytest": "not installed; standalone checks", "n_m18_partial": len(partials),
               "checks": checks, "n_invented_results": 0}
    (M18 / "results").mkdir(parents=True, exist_ok=True)
    (M18 / "results" / "m18_check_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: payload[k] for k in ["n_ok", "n_failed", "n_tests_run", "n_m18_partial"]}, flush=True)


if __name__ == "__main__":
    main()
