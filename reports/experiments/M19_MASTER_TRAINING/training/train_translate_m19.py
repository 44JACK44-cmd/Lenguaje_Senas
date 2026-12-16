"""M18 Blocks F/G: Transformer seq2seq on verified parallel pairs
(gloss Layer1 sequence <-> Spanish sentence from Aprendo SRT_SENTENCE/SRT_SIGN).
Both directions trained and evaluated separately. Selection by validation BLEU.
Test evaluated once per direction after selection. Tiny corpus (155 train pairs):
results expectedly poor; no fictitious translation claimed.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m19_common import M18, M19, ROOT, read_csv_rows, setup_log, write_csv, write_json  # noqa: E402

EPOCHS = 150
BATCH = 16
PAD, BOS, EOS, UNK = 0, 1, 2, 3


def spanish_tokens(text):
    return re.findall(r"[a-záéíóúñ0-9]+", (text or "").lower())


def bleu(hyps, refs):
    # corpus BLEU-4 with add-1 smoothing (per sentence averaged on valid pairs)
    def ngrams(toks, n):
        return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)) if len(toks) >= n else Counter()
    scores = []
    for h, r in zip(hyps, refs):
        if not h or not r:
            scores.append(0.0); continue
        precs = []
        for n in range(1, 5):
            hg, rg = ngrams(h, n), ngrams(r, n)
            match = sum((hg & rg).values())
            precs.append((match + 1) / (max(1, sum(hg.values())) + 1))
        bp = 1.0 if len(h) >= len(r) else math.exp(1 - len(r) / max(1, len(h)))
        scores.append(bp * math.exp(sum(math.log(p) for p in precs) / 4))
    return float(np.mean(scores)) if scores else 0.0


def chrf(hyps, refs, max_n=6, beta=2.0):
    def fscore(h, r):
        if not h and not r:
            return 1.0
        if not h or not r:
            return 0.0
        hs, rs = " ".join(h), " ".join(r)
        ps, rs_ = [], []
        for n in range(1, max_n + 1):
            hg = Counter(hs[i:i + n] for i in range(len(hs) - n + 1))
            rg = Counter(rs[i:i + n] for i in range(len(rs) - n + 1))
            m = sum((hg & rg).values())
            ps.append(m / max(1, sum(hg.values()))); rs_.append(m / max(1, sum(rg.values())))
        P = float(np.mean(ps)); R = float(np.mean(rs_))
        if P + R == 0:
            return 0.0
        return (1 + beta * beta) * P * R / (beta * beta * P + R)
    return float(np.mean([fscore(h, r) for h, r in zip(hyps, refs)])) if hyps else 0.0


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d=128):
        super().__init__()
        self.d = d
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d, padding_idx=PAD)
        self.pos_enc = nn.Embedding(512, d)
        self.pos_dec = nn.Embedding(512, d)
        self.transformer = nn.Transformer(d_model=d, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                                          dim_feedforward=256, dropout=0.2, batch_first=True)
        self.out = nn.Linear(d, tgt_vocab)

    def forward(self, src, tgt_in):
        sp = torch.arange(src.size(1), device=src.device)[None, :]
        tp = torch.arange(tgt_in.size(1), device=tgt_in.device)[None, :]
        se = self.src_emb(src) + self.pos_enc(sp)
        te = self.tgt_emb(tgt_in) + self.pos_dec(tp)
        mask = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=tgt_in.device)
        h = self.transformer(se, te, tgt_mask=mask, src_key_padding_mask=(src == PAD), tgt_key_padding_mask=(tgt_in == PAD),
                             memory_key_padding_mask=(src == PAD))
        return self.out(h)

    @torch.no_grad()
    def greedy(self, src_ids, max_len=40):
        self.eval()
        src = torch.tensor([src_ids], dtype=torch.long)
        sp = torch.arange(src.size(1))[None, :]
        mem = self.transformer.encoder(self.src_emb(src) + self.pos_enc(sp), src_key_padding_mask=(src == PAD))
        ys = [BOS]
        for _ in range(max_len):
            tgt = torch.tensor([ys], dtype=torch.long)
            tp = torch.arange(tgt.size(1))[None, :]
            te = self.tgt_emb(tgt) + self.pos_dec(tp)
            mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1))
            h = self.transformer.decoder(te, mem, tgt_mask=mask, memory_key_padding_mask=(src == PAD))
            nxt = int(self.out(h)[0, -1].argmax().item())
            if nxt == EOS:
                break
            ys.append(nxt)
        return ys[1:]


class BiLSTMAttn(nn.Module):
    """BiLSTM encoder + LSTM decoder with dot attention (same IO contract as Seq2Seq)."""

    def __init__(self, src_vocab, tgt_vocab, d=128):
        super().__init__()
        self.d = d
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d, padding_idx=PAD)
        self.encoder = nn.LSTM(d, d, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.dec_cell = nn.LSTMCell(d + 2 * d, 2 * d)
        self.bridge = nn.Linear(2 * d, 2 * d)
        self.out = nn.Linear(2 * d, tgt_vocab)

    def _encode(self, src):
        emb = self.src_emb(src)
        enc, (h, c) = self.encoder(emb)
        h0 = torch.tanh(self.bridge(torch.cat([h[-2], h[-1]], dim=1)))
        c0 = torch.tanh(self.bridge(torch.cat([c[-2], c[-1]], dim=1)))
        return enc, h0, c0

    def forward(self, src, tgt_in):
        enc, h, c = self._encode(src)
        outs = []
        for t in range(tgt_in.size(1)):
            scores = torch.bmm(enc, h.unsqueeze(-1)).squeeze(-1)
            scores = scores.masked_fill(src == PAD, -1e9)
            attn = torch.softmax(scores, dim=1)
            ctx = torch.bmm(attn.unsqueeze(1), enc).squeeze(1)
            h, c = self.dec_cell(torch.cat([self.tgt_emb(tgt_in[:, t]), ctx], dim=1), (h, c))
            outs.append(self.out(h))
        return torch.stack(outs, dim=1)

    @torch.no_grad()
    def greedy(self, src_ids, max_len=40):
        self.eval()
        src = torch.tensor([src_ids], dtype=torch.long)
        enc, h, c = self._encode(src)
        inp = torch.tensor([BOS], dtype=torch.long)
        out = []
        for _ in range(max_len):
            scores = torch.bmm(enc, h.unsqueeze(-1)).squeeze(-1)
            attn = torch.softmax(scores, dim=1)
            ctx = torch.bmm(attn.unsqueeze(1), enc).squeeze(1)
            h, c = self.dec_cell(torch.cat([self.tgt_emb(inp), ctx], dim=1), (h, c))
            nxt = int(self.out(h).argmax(dim=1).item())
            if nxt == EOS:
                break
            out.append(nxt)
            inp = torch.tensor([nxt], dtype=torch.long)
        return out


def build_vocab(seqs, min_count=2):
    c = Counter()
    for s in seqs:
        c.update(s)
    toks = sorted(t for t, n in c.items() if n >= min_count)
    stoi = {t: i + 4 for i, t in enumerate(toks)}
    itos = {i: t for t, i in stoi.items()}
    itos.update({PAD: "<pad>", BOS: "<bos>", EOS: "<eos>", UNK: "<unk>"})
    return stoi, itos


def encode(tokens, stoi):
    return [BOS] + [stoi.get(t, UNK) for t in tokens] + [EOS]


def pad_batch(seqs, device="cpu"):
    mx = max(len(s) for s in seqs)
    arr = np.full((len(seqs), mx), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = s
    return torch.from_numpy(arr)


def train_direction(name, pairs, src_key, tgt_key, arch_name="transformer", exp_suffix=""):
    """pairs: list of dicts with src/tgt token lists + split."""
    exp = f"m19_translate_{name}{exp_suffix}"
    run_dir = M19 / "runs" / exp; ckpt_dir = M19 / "checkpoints" / exp
    run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    tr = [p for p in pairs if p["n_split"] == "train"]
    va = [p for p in pairs if p["n_split"] == "validation"]
    te = [p for p in pairs if p["n_split"] == "test"]
    s_stoi, s_itos = build_vocab([p[src_key] for p in tr], 2)
    t_stoi, t_itos = build_vocab([p[tgt_key] for p in tr], 2)
    torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)
    model = Seq2Seq(len(s_stoi) + 4, len(t_stoi) + 4) if arch_name == "transformer" else BiLSTMAttn(len(s_stoi) + 4, len(t_stoi) + 4)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.05)

    def evaluate(split_pairs):
        model.eval()
        hyps, refs = [], []
        for p in split_pairs:
            hyp_ids = model.greedy(encode(p[src_key], s_stoi))
            hyps.append([t_itos.get(i, "<unk>") for i in hyp_ids])
            refs.append(list(p[tgt_key]))
        return bleu(hyps, refs), chrf(hyps, refs), hyps

    best_bleu = -1.0; best_epoch = 0; patience_left = 25; history = []
    t_begin = time.time()
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng(4242 + epoch)
        perm = rng.permutation(len(tr))
        tot = 0.0; seen = 0
        for s in range(0, len(tr), BATCH):
            part = [tr[i] for i in perm[s:s + BATCH]]
            src = pad_batch([encode(p[src_key], s_stoi) for p in part])
            tgt_full = [encode(p[tgt_key], t_stoi) for p in part]
            tgt_in = pad_batch([t[:-1] for t in tgt_full])
            tgt_out = pad_batch([t[1:] for t in tgt_full])
            opt.zero_grad()
            logits = model(src, tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += float(loss.item()) * len(part); seen += len(part)
        sched.step()
        vb, vc, _ = evaluate(va)
        rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_loss": 0.0, "val_accuracy": 0.0,
               "val_macro_f1": 0.0, "val_bleu": vb, "val_chrf": vc, "lr": float(opt.param_groups[0]["lr"])}
        history.append(rec)
        with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if vb > best_bleu + 1e-12:
            best_bleu = vb; best_epoch = epoch; patience_left = 25
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
        payload = {"experiment": exp, "dataset": "aprendo_parallel", "branch": "LSP", "arch": arch_name,
                   "profile": "standard", "status": "training", "epoch": epoch, "epochs_total": EPOCHS,
                   "n_parameters": n_parameters, "device": "cpu", "seed": 4242, "best_epoch": best_epoch,
                   "best_val_macro_f1": 0.0, "best_val_bleu": best_bleu, "elapsed_s": time.time() - t_begin,
                   "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_train": len(tr), "n_val": len(va),
                   "error": None, "last": rec}
        if epoch > 1:
            per = payload["elapsed_s"] / (epoch - 1)
            payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
        tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
        if epoch == 1 or epoch % 20 == 0:
            print(f"{exp} epoch {epoch} loss={rec['train_loss']:.3f} val_bleu={vb:.4f} val_chrf={vc:.4f}", flush=True)
        if patience_left <= 0:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    vb, vc, hyps_val = evaluate(va)
    tb, tc, hyps_test = evaluate(te)
    torch.save({"experiment": exp, "arch": arch_name, "kind": arch_name,
                "src_stoi": s_stoi, "tgt_stoi": t_stoi, "state_dict": model.state_dict(),
                "n_parameters": n_parameters, "n_label_verified": False}, ckpt_dir / "checkpoint_best.pt")
    write_json(ckpt_dir / "vocab.json", {"src": s_itos, "tgt": t_itos, "direction": name})
    metrics = {"experiment": exp, "dataset": "Aprendo_parallel", "branch": "LSP", "arch": arch_name, "kind": arch_name,
               "feature": "gloss_tokens<->spanish_tokens", "n_classes": len(t_stoi) + 4, "n_features": 0,
               "n_train": len(tr), "n_validation": len(va), "n_val": len(va), "n_test": len(te),
               "n_samples": len(tr) + len(va), "n_epochs": EPOCHS, "n_epochs_run": epoch, "n_best_epoch": best_epoch,
               "n_best_val_bleu": best_bleu, "val_bleu_at_best": vb, "val_chrf_at_best": vc,
               "n_test_bleu_once": tb, "n_test_chrf_once": tc,
               "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
               "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": "none_token_sequences",
               "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED", "n_language": "LSP->ES" if name == "lsp_to_es" else "ES->LSP",
               "n_test_evaluated_once_after_selection": True, "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19",
               "n_config": {"epochs": EPOCHS, "batch": BATCH, "d_model": 128, "arch": arch_name}, "n_state": "VALIDATED_CANDIDATE",
               "n_metric_split": "validation; test once in this script after selection"}
    write_json(ckpt_dir / "metrics.json", metrics)
    rows_out = []
    for p, h in zip(te, hyps_test):
        rows_out.append({"pair_id": p["pair_id"], "ref": " ".join(p[tgt_key]), "hyp": " ".join(h), "src": " ".join(p[src_key])})
    write_csv(ckpt_dir / "test_predictions.csv", rows_out)
    write_csv(ckpt_dir / "training_history.csv", history)
    payload["status"] = "completed"
    tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
    print(f"done {exp} best_val_bleu={best_bleu:.4f}@{best_epoch} test_bleu={tb:.4f} test_chrf={tc:.4f}", flush=True)
    return metrics


def main():
    setup_log("train_translate_m19")
    rows = []
    for r in read_csv_rows(M18 / "corpus" / "parallel_aprendo_sentences.csv"):
        gloss = json.loads(r["gloss_tokens_layer1"])
        span = spanish_tokens(r["spanish_original"])
        if gloss and span:
            rows.append({"pair_id": r["pair_id"], "n_split": r["n_split"], "gloss": gloss, "spanish": span})
    extra = []
    for r in read_csv_rows(M19 / "corpus" / "parallel_extra_voice_train.csv"):
        gloss = json.loads(r["gloss_tokens_layer1"])
        span = spanish_tokens(r["spanish_original"])
        if gloss and span:
            extra.append({"pair_id": r["pair_id"], "n_split": "train", "gloss": gloss, "spanish": span})
    print(f"pairs usable v1={len(rows)} extra_voice_train={len(extra)}", flush=True)
    m1 = train_direction("lsp_to_es", rows, "gloss", "spanish", arch_name="bilstm_attn", exp_suffix="_bilstmattn")
    m2 = train_direction("es_to_lsp", rows, "spanish", "gloss", arch_name="bilstm_attn", exp_suffix="_bilstmattn")
    m3 = train_direction("lsp_to_es", rows + extra, "gloss", "spanish", arch_name="transformer", exp_suffix="_transformer_expanded")
    write_json(M19 / "results" / "translation_report.json", {"bilstm_lsp_to_es": m1, "bilstm_es_to_lsp": m2, "transformer_expanded_lsp_to_es": m3})
    return 0


if __name__ == "__main__":
    sys.exit(main())
