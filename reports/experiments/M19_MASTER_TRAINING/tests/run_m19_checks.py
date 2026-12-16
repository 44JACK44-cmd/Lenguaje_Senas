"""M19 standalone tests (pytest not installed)."""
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
from m19_common import FINAL, M18, M19, ROOT  # noqa: E402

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
        fah = np.load(M19 / "features" / "fahxzy_bodyrel90_32.npz", allow_pickle=True)
        ses = np.load(M19 / "features" / "sesiones_windows_bodyrel90.npz", allow_pickle=True)
        record("FAHXZY cache 38 + Sesiones windows 60", np.asarray(fah["X"]).shape[0] == 38 and len(ses["sample_ids"]) == 60,
               f"fahxzy={np.asarray(fah['X']).shape} sesiones={len(ses['sample_ids'])}")
        import csv as _csv
        extra = list(_csv.DictReader(open(M19 / "corpus" / "parallel_extra_voice_train.csv", encoding="utf-8")))
        record("parallel extra voice pairs (train only)", len(extra) >= 20 and all(r["n_split"] == "train" for r in extra), str(len(extra)))
        util = list(_csv.DictReader(open(M19 / "manifests" / "utilization_matrix.csv", encoding="utf-8")))
        record("utilization matrix present + PUCP305 exclusion", any("EXCLUSIÓN DEFINITIVA" in r["motivo_exclusion"] for r in util), "")
    except Exception as exc:
        record("prep", False, str(exc))

    # checkpoint loads per family
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("m16_trainer_m19test", ROOT / "reports/experiments/M16_SUPERVISION_QUALITY/training/train_m16.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        spec2 = importlib.util.spec_from_file_location("m19_iso_trainer", M19 / "training" / "train_isolated_m19.py")
        mod2 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(mod2)
        for exp, arch in [("m19_dgi_temporalcnn", "temporalcnn"), ("m19_dgi_conformer", "conformer"),
                          ("m19_dgi_tcn_contrastive", "tcn"), ("m19_aprendo_tcn_contrastive", "tcn")]:
            metrics = json.loads((M19 / "checkpoints" / exp / "metrics.json").read_text(encoding="utf-8"))
            ck = torch.load(M19 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            m = mod2.build_model(arch, int(metrics["n_features"]), int(metrics["n_classes"]), dropout=0.25)
            m.load_state_dict(ck["state_dict"]); m.eval()
            with torch.no_grad():
                y = m(torch.randn(1, 32, int(metrics["n_features"])))
            record(f"isolated load {exp}", tuple(y.shape) == (1, int(metrics["n_classes"])), "")
        from train_continuous_m19 import Seq2SeqAttention, ConformerCTC
        ck = torch.load(M19 / "checkpoints" / "m19_cont_seq2seq_attention" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        ms = Seq2SeqAttention(90, int(ck["n_tokens"])); ms.load_state_dict(ck["state_dict"]); ms.eval()
        ids = ms.decode_greedy(torch.randn(1, 40, 90))
        record("continuous seq2seq loads + greedy decode", isinstance(ids, list), str(ids[:5]))
        ck2 = torch.load(M19 / "checkpoints" / "m19_cont_conformer_ctc" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        mc = ConformerCTC(90, int(ck2["n_classes"])); mc.load_state_dict(ck2["state_dict"]); mc.eval()
        with torch.no_grad():
            y = mc(torch.randn(1, 40, 90))
        record("continuous conformer loads variable-T", tuple(y.shape) == (1, 40, int(ck2["n_classes"])), "")
    except Exception as exc:
        record("M19 checkpoint loads", False, str(exc))

    try:
        from train_translate_m19 import Seq2Seq, BiLSTMAttn
        for exp, cls in [("m19_translate_lsp_to_es_bilstmattn", BiLSTMAttn), ("m19_translate_es_to_lsp_bilstmattn", BiLSTMAttn),
                         ("m19_translate_lsp_to_es_transformer_expanded", Seq2Seq)]:
            ck = torch.load(M19 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            mt = cls(len(ck["src_stoi"]) + 4, len(ck["tgt_stoi"]) + 4)
            mt.load_state_dict(ck["state_dict"]); mt.eval()
            out = mt.greedy([1, next(iter(ck["src_stoi"].values()))])
            record(f"translation loads+greedy {exp}", isinstance(out, list), str(out[:4]))
        from train_asl_resnet_m19 import SmallResNet
        ck = torch.load(M19 / "checkpoints" / "m19_asl_signalpha_resnet" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        mr = SmallResNet(int(ck["n_classes"])); mr.load_state_dict(ck["state_dict"]); mr.eval()
        with torch.no_grad():
            y = mr(torch.randn(1, 1, 32, 32))
        record("ASL ResNet loads", tuple(y.shape) == (1, int(ck["n_classes"])), "")
        from train_generation_m19 import PoseGenerator
        ck = torch.load(M19 / "checkpoints" / "m19_generation_gru_pose" / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        mg = PoseGenerator(len(ck["vocab"])); mg.load_state_dict(ck["state_dict"]); mg.eval()
        with torch.no_grad():
            y = mg(torch.tensor([0]), torch.randn(1, 32, 90))
        record("generation GRU loads", tuple(y.shape) == (1, 31, 90), "")
    except Exception as exc:
        record("translation/ASL/generation loads", False, str(exc))

    try:
        manifest = {}
        for line in (FINAL / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, rel = line.split("  ", 1); manifest[rel.strip()] = h.strip()
        new_entries = [r for r in manifest if r.startswith("m19/")]
        ok_hash = all(sha256_of(FINAL / r) == manifest[r] for r in new_entries)
        record("M19 exports in manifest + hashes verify", ok_hash and len(new_entries) >= 40, f"m19_entries={len(new_entries)} total={len(manifest)}")
        record("M17 frozen dirs still present", (FINAL / "lsp" / "dgi156" / "model.pt").exists(), "")
    except Exception as exc:
        record("exports/hashes", False, str(exc))

    def fetch(url, method="GET", body=None):
        req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", errors="replace")

    try:
        st, page = fetch("http://127.0.0.1:8770/")
        record("M19 dashboard serves", st == 200 and "M19 Monitor" in page, f"bytes={len(page)}")
        st, body = fetch("http://127.0.0.1:8770/api/runs")
        runs = json.loads(body).get("runs", [])
        record("M19 dashboard /api/runs", st == 200 and len(runs) >= 8, f"n={len(runs)}")
        try:
            fetch("http://127.0.0.1:8770/api/train/start", method="POST", body={"dataset": "dgi", "arch": "cnn", "profile": "fast"})
            record("dashboard whitelist", False, "no rejection")
        except urllib.error.HTTPError as e:
            record("dashboard whitelist", e.code == 400, f"code={e.code}")
    except Exception as exc:
        record("M19 dashboard API", False, str(exc))

    iso = ROOT / "reports/experiments/M7_LSP_CORPUS/annotations/isolated_reviews.jsonl"
    record("human ledger untouched (0 bytes)", (not iso.exists() or iso.stat().st_size == 0), "")
    partials = [str(p) for p in M19.rglob("*.partial") if p.is_file()]
    payload = {"n_ok": sum(1 for c in checks if c["status"] == "PASSED"), "n_failed": sum(1 for c in checks if c["status"] == "FAILED"),
               "n_tests_run": len(checks), "n_pytest": "not installed; standalone checks", "n_m19_partial": len(partials),
               "checks": checks, "n_invented_results": 0}
    (M19 / "results").mkdir(parents=True, exist_ok=True)
    (M19 / "results" / "m19_check_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: payload[k] for k in ["n_ok", "n_failed", "n_tests_run", "n_m19_partial"]}, flush=True)


if __name__ == "__main__":
    main()
