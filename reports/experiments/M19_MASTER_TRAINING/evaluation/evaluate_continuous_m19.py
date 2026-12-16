"""M19 continuous winner test evaluation (once, after val selection).
Winner by validation complete CER: seq2seq_attention (0.9355) vs conformer/cnnbilstm (1.0).
Primary: complete test refs. Secondary: filtered refs on partial-usable test seqs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from m19_common import M13, M19, ROOT, read_csv_rows, setup_log, write_csv, write_json  # noqa: E402
from train_continuous_m19 import Seq2SeqAttention, cer_of  # noqa: E402


def main():
    setup_log("evaluate_continuous_m19")
    exp = "m19_cont_seq2seq_attention"
    rows = read_csv_rows(M13 / "manifests" / "sequence_pools.csv")
    vocab = json.loads((M13 / "manifests" / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    vocab_set = set(vocab)
    z = np.load(ROOT / "reports/experiments/M12_SEQUENTIAL_RECOVERY/features/m12_sequences_bodyrel90.npz", allow_pickle=True)
    feat = {str(s): np.asarray(x, dtype=np.float32) for s, x in zip(z["sample_ids"].astype(str), list(z["X"]))}
    sc = np.load(M19 / "checkpoints" / exp / "scaler_train_only.npz", allow_pickle=True)
    mean = np.asarray(sc["mean"]).reshape(-1); std = np.asarray(sc["std"]).reshape(-1)
    ck = torch.load(M19 / "checkpoints" / exp / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    model = Seq2SeqAttention(90, len(vocab))
    model.load_state_dict(ck["state_dict"]); model.eval()

    def prep(mode):
        data = []
        for r in rows:
            if r["n_split"] != "test" or r["eligible_training_pool"] != "True":
                continue
            toks = json.loads(r["token_layer1_json"])
            if mode == "complete":
                if not all(t in vocab_set for t in toks):
                    continue
                kept = toks
            else:
                kept = [t for t in toks if t in vocab_set]
                if len(kept) < 2:
                    continue
            x = feat.get(r["sequence_id"])
            if x is not None:
                data.append((r["sequence_id"], x, kept))
        return data

    def run(mode):
        data = prep(mode)
        refs, hyps, rows_out = [], [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for sid, x, tgt in data:
                xs = ((x - mean) / (std + 1e-6)).astype(np.float32)
                ids = model.decode_greedy(torch.from_numpy(xs[None, :, :]))
                hyp = [vocab[k - 1] for k in ids if 1 <= k <= len(vocab)]
                refs.append(list(tgt)); hyps.append(hyp)
                rows_out.append({"sample_id": sid, "ref": " ".join(tgt), "hyp": " ".join(hyp)})
        cer, exact = cer_of(refs, hyps)
        return {"cer": cer, "exact": exact, "n": len(data), "seconds": time.perf_counter() - t0, "rows": rows_out}

    prim = run("complete")
    sec = run("partial")
    write_csv(M19 / "checkpoints" / exp / "test_predictions_complete.csv", prim["rows"])
    rep = {"winner_experiment": exp, "selection_rule": "best validation complete CER among M19 continuous (seq2seq 0.9355 vs conformer/cnnbilstm 1.0); tie-break not needed",
           "n_test_evaluated_once": True, "n_test_complete": prim["n"], "n_test_token_cer_complete": prim["cer"],
           "n_test_exact_match_rate_complete": prim["exact"], "n_test_filtered_secondary": sec["n"],
           "n_test_token_cer_filtered_secondary": sec["cer"], "n_test_exact_match_rate_filtered_secondary": sec["exact"],
           "n_inference_seconds_test_complete": prim["seconds"]}
    write_json(M19 / "checkpoints" / exp / "test_evaluation.json", rep)
    write_json(M19 / "results" / "continuous_test_report.json", rep)
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
