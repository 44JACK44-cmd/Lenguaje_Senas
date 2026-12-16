"""M18 Block E: structured linguistic representation of gloss sequences.
Records only observable structure (order, repetitions, fingerspelling spans,
compounds, OOV vs a vocabulary). No invented grammar rules; anything requiring
competent LSP judgment is flagged REQUIRES_LSP_VALIDATION.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m18_common import M18, setup_log, write_json  # noqa: E402

FINGERSPELL_RE = re.compile(r"^[A-ZÁÉÍÓÚÑ](-[A-ZÁÉÍÓÚÑ]){1,}$")


def build_representation(tokens, vocab_set=None):
    toks = list(tokens)
    counts = Counter(toks)
    reps = [{"token": t, "count": c} for t, c in counts.items() if c > 1]
    fingerspelling = [{"token": t, "letters": t.split("-"), "position": i} for i, t in enumerate(toks) if FINGERSPELL_RE.match(t or "")]
    compounds = [{"token": t, "position": i} for i, t in enumerate(toks) if " " in t]
    unknown = [t for t in toks if vocab_set is not None and t not in vocab_set]
    return {
        "tokens": toks,
        "n_tokens": len(toks),
        "order_positions": list(range(len(toks))),
        "repetitions": reps,
        "fingerspelling_spans": fingerspelling,
        "compound_tokens": compounds,
        "unknown_tokens": unknown,
        "spanish_equivalence_claimed": False,
        "notes": "gloss tokens are NOT Spanish words; structure only, no grammar rules invented",
        "requires_lsp_validation_for": ["semantic roles/order interpretation", "non-manual markers", "spatial referencing", "variant equivalence"],
    }


def main():
    setup_log("linguistic_representation_m18")
    from m18_common import read_csv_rows
    rows = read_csv_rows(M18 / "corpus" / "parallel_aprendo_sentences.csv")
    vocab = set()
    for r in rows:
        if r["n_split"] == "train":
            vocab.update(json.loads(r["gloss_tokens_layer1"]))
    out = []
    for r in rows:
        toks = json.loads(r["gloss_tokens_layer1"])
        rep = build_representation(toks, vocab)
        out.append({"pair_id": r["pair_id"], "n_split": r["n_split"], "source_video": r["source_video"],
                    "spanish_original": r["spanish_original"], "representation": rep})
    path = M18 / "corpus" / "linguistic_representations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(M18 / "results" / "linguistic_representation_report.json",
               {"n_representations": len(out), "vocab_train_gloss_tokens_ge1": len(vocab),
                "n_with_fingerspelling": int(sum(1 for r in out if r["representation"]["fingerspelling_spans"])),
                "n_with_unknown_tokens": int(sum(1 for r in out if r["representation"]["unknown_tokens"]))})
    print(f"representations: {len(out)}", flush=True)


if __name__ == "__main__":
    main()
