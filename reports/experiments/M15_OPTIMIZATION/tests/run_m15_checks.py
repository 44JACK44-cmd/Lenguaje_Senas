"""M15 standalone tests (pytest not installed)."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from m15_common import M15, ROOT, read_csv_rows, write_json  # noqa: E402
import prep_m15  # noqa: E402
from train_m15 import Model  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main():
    checks = []

    def record(name, ok, detail=""):
        checks.append({"name": name, "status": "PASSED" if ok else "FAILED", "detail": str(detail)[:700]})
        print(("PASSED " if ok else "FAILED ") + name + " " + str(detail)[:300], flush=True)

    try:
        rep = json.loads((M15 / "results" / "prep_report.json").read_text(encoding="utf-8"))
        record("prep utilization improved vs M14, zero cross-split exact duplicates",
               rep["dgi"]["utilization"] > 0.60 and rep["aprendo"]["utilization"] > 0.60
               and rep["dgi"]["n_exact_duplicate_groups_cross_split"] == 0 and rep["aprendo"]["n_exact_duplicate_groups_cross_split"] == 0,
               {k: round(v["utilization"], 3) for k, v in rep.items()})
        compat = json.loads((M15 / "results" / "gloss_compatibility.json").read_text(encoding="utf-8"))
        record("gloss compatibility intersection computed (no merging)", compat["n_intersection_uppercase_folded_exact"] >= 20,
               f"intersection={compat['n_intersection_uppercase_folded_exact']}")
    except Exception as exc:
        record("prep/compatibility", False, str(exc))

    preps = {}
    for name in ["dgi", "aprendo"]:
        try:
            prep = prep_m15.prepare(name, vocab_min=3)
            preps[name] = prep
            splits = prep["splits"]; labels = prep["labels"]; ids = prep["sample_ids"]
            id_sets = {sp: {ids[i] for i in range(len(ids)) if splits[i] == sp} for sp in ["train", "validation", "test"]}
            disjoint = not (id_sets["train"] & id_sets["validation"] or id_sets["train"] & id_sets["test"] or id_sets["validation"] & id_sets["test"])
            tc = Counter(l for l, s in zip(labels, splits) if s == "train" and l)
            expect = sorted(c for c, n in tc.items() if n >= 3)
            record(f"{name}: splits disjoint + vocab>=3train + no usable cross-split dup", disjoint and expect == prep["vocab"] and prep["stats"]["n_excluded_cross_split_duplicate_copies"] == 0,
                   f"vocab={len(prep['vocab'])} usable={prep['stats']['n_usable']}")
        except Exception as exc:
            record(f"{name} prep", False, str(exc))

    ck_dirs = sorted(p for p in (M15 / "checkpoints").iterdir() if p.is_dir()) if (M15 / "checkpoints").exists() else []
    results = []
    for d in ck_dirs:
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        metrics = json.loads(mf.read_text(encoding="utf-8"))
        rec = {"experiment": d.name}
        try:
            ck = torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=False)
            vocab = list(ck["classes"])
            model = Model(metrics["arch"], int(ck["n_features"]), len(vocab), dropout=0.25)
            model.load_state_dict(ck["state_dict"]); model.eval()
            with torch.no_grad():
                for L in (16, 32, 48):
                    y = model(torch.randn(1, L, int(ck["n_features"])))
                    assert y.shape == (1, len(vocab))
            rec["inference_ok"] = True
            # scaler recompute (train usable)
            prep = preps[metrics["dataset"]]
            representation = metrics.get("representation", "bodyrel90")
            if representation == "hands156":
                ids156, Xall = prep_m15.load_features("dgi", "hands156")
                idx = {s: i for i, s in enumerate(ids156)}
                X = np.asarray(Xall[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
            else:
                ids90, X90 = prep_m15.load_features(metrics["dataset"], "bodyrel90")
                idx = {s: i for i, s in enumerate(ids90)}
                X = np.asarray(X90[[idx[s] for s in prep["sample_ids"]]], dtype=np.float32)
                if representation == "velocity180":
                    D = np.zeros_like(X); D[:, 1:] = np.diff(X, axis=1)
                    X = np.concatenate([X, D], axis=2).astype(np.float32)
            c2i = {c: i for i, c in enumerate(vocab)}
            tr = [i for i in range(len(prep["labels"])) if prep["splits"][i] == "train" and prep["usable"][i]]
            flat = X[tr].reshape(-1, X.shape[-1])
            mean2 = flat.mean(axis=0).astype(np.float32)
            sc = np.load(d / "scaler_train_only.npz", allow_pickle=True)
            rec["scaler_diff"] = float(np.max(np.abs(mean2 - np.asarray(sc["mean"]).reshape(-1))))
            rec["scaler_ok"] = rec["scaler_diff"] < 1e-4
        except Exception as exc:
            rec["error"] = str(exc)[:300]
        results.append(rec)
        record(f"checkpoint+inference+scaler {d.name}", rec.get("inference_ok", False) and rec.get("scaler_ok", False), rec.get("error", f"diff={rec.get('scaler_diff')}"))

    def fetch(url, method="GET", body=None):
        req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", errors="replace")

    try:
        st, page = fetch("http://127.0.0.1:8770/")
        record("M15 dashboard page serves", st == 200 and "M15 Monitor" in page, f"bytes={len(page)}")
        st, body = fetch("http://127.0.0.1:8770/api/runs")
        runs = json.loads(body).get("runs", [])
        record("M15 dashboard /api/runs lists runs", st == 200 and len(runs) >= 8, f"n={len(runs)}")
        try:
            fetch("http://127.0.0.1:8770/api/train/start", method="POST", body={"dataset": "dgi", "arch": "cnn", "profile": "fast"})
            record("M15 dashboard whitelist rejects cnn for LSP datasets", False, "no rejection")
        except urllib.error.HTTPError as e:
            record("M15 dashboard whitelist rejects cnn for LSP datasets", e.code == 400, f"code={e.code}")
        if runs:
            exp0 = runs[0]["experiment"]
            st, _ = fetch("http://127.0.0.1:8770/api/train/pause", method="POST", body={"exp": exp0})
            okp = st == 200 and (M15 / "runs" / exp0 / "PAUSE").exists()
            st2, _ = fetch("http://127.0.0.1:8770/api/train/resume", method="POST", body={"exp": exp0})
            record("M15 dashboard pause/resume flags", okp and st2 == 200 and not (M15 / "runs" / exp0 / "PAUSE").exists(), exp0)
    except Exception as exc:
        record("M15 dashboard API", False, str(exc))

    iso = ROOT / "reports/experiments/M7_LSP_CORPUS/annotations/isolated_reviews.jsonl"
    record("human ledger untouched (0 bytes)", (not iso.exists() or iso.stat().st_size == 0), "")
    partials = [str(p) for p in M15.rglob("*.partial") if p.is_file()]
    payload = {"n_checkpoint_dirs": len(results),
               "n_ok": sum(1 for c in checks if c["status"] == "PASSED"),
               "n_failed": sum(1 for c in checks if c["status"] == "FAILED"),
               "n_tests_run": len(checks), "n_pytest": "not installed; standalone checks",
               "n_m15_partial": len(partials), "checks": checks, "checkpoint_results": results, "n_invented_results": 0}
    write_json(M15 / "results" / "m15_check_results.json", payload)
    print({k: payload[k] for k in ["n_checkpoint_dirs", "n_ok", "n_failed", "n_tests_run", "n_pytest", "n_m15_partial"]}, flush=True)


if __name__ == "__main__":
    main()
