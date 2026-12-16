"""M18 Block D: continuous recognition on M13 complete-reference pools (no new
supervision exists; architectures/init are the new variables).
- transformer_ctc: LightTransformer encoder submodules (M1) -> CTC head
- tcn_ctc_sslinit: M5 TCN encoder initialized from M18 SSL -> CTC head
Selection: validation token CER on complete refs. Test untouched here.
State files in runs/<exp>/ for the dashboard.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from m19_common import M13, M18, M19, ROOT, load_m1_models, load_m5_tcn, read_csv_rows, setup_log, write_csv, write_json  # noqa: E402

EPOCHS = 100
PATIENCE = 30
BATCH = 16


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def ctc_min_len(t):
    return len(t) + sum(1 for a, b in zip(t, t[1:]) if a == b)


def edit_distance(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1))
    return dp[n][m]


def cer_of(refs, hyps):
    tot = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    refn = sum(len(r) for r in refs)
    exact = sum(1 for r, h in zip(refs, hyps) if r == h)
    return tot / max(1, refn), exact / max(1, len(refs))


class TransformerCTC(nn.Module):
    def __init__(self, in_dim, n_out):
        super().__init__()
        mm = load_m1_models()
        self.lt = mm.LightTransformer(in_dim, 2, d_model=64, nhead=4, n_layers=2, dropout=0.15, max_len=256)
        self.head = nn.Linear(64, n_out)

    def forward(self, x):
        z = self.lt.proj(x)
        z = z + self.lt.pos[:, :z.size(1)]
        z = self.lt.encoder(z)
        z = self.lt.norm(z)
        return self.head(z)


class TcnCTC(nn.Module):
    def __init__(self, in_dim, n_out):
        super().__init__()
        self.tcn = load_m5_tcn().TCNClassifier(in_dim, 2, channels=64, dropout=0.25)
        self.head = nn.Linear(64, n_out)

    def forward(self, x):
        return self.head(self.tcn.encode(x))


class ConformerCTC(nn.Module):
    def __init__(self, in_dim, n_out, d_model=64):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                                           dropout=0.15, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.conv = nn.Sequential(nn.Conv1d(d_model, d_model, 5, padding=2, groups=d_model), nn.GELU(),
                                  nn.Conv1d(d_model, d_model, 1))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)

    def forward(self, x):
        h = self.proj(x)
        h = self.encoder(h)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.head(self.norm(h))


class CnnBilstmCTC(nn.Module):
    def __init__(self, in_dim, n_out):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_dim, 64, 5, padding=2), nn.GELU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(64, 64, num_layers=1, bidirectional=True, dropout=0.2, batch_first=True)
        self.head = nn.Linear(128, n_out)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(h)


class Seq2SeqAttention(nn.Module):
    """TCN encoder + GRU attention decoder. Token ids: PAD0, tokens 1..V, BOS=V+1, EOS=V+2."""

    def __init__(self, in_dim, n_tokens):
        super().__init__()
        self.n_tokens = n_tokens
        self.bos = n_tokens + 1
        self.eos = n_tokens + 2
        self.tcn = load_m5_tcn().TCNClassifier(in_dim, 2, channels=64, dropout=0.25)
        self.enc_proj = nn.Linear(64, 128)
        self.emb = nn.Embedding(n_tokens + 3, 128, padding_idx=0)
        self.gru = nn.GRUCell(128 + 128, 128)
        self.head = nn.Linear(128, n_tokens + 3)

    def encode(self, x):
        return self.enc_proj(self.tcn.encode(x))

    def _step(self, enc, h, inp):
        scores = torch.bmm(enc, h.unsqueeze(-1)).squeeze(-1)
        attn = torch.softmax(scores, dim=1)
        ctx = torch.bmm(attn.unsqueeze(1), enc).squeeze(1)
        h2 = self.gru(torch.cat([self.emb(inp), ctx], dim=1), h)
        return self.head(h2), h2

    def forward_train(self, x, tgt_in):
        enc = self.encode(x)
        h = enc.mean(dim=1)
        outs = []
        for t in range(tgt_in.size(1)):
            logit, h = self._step(enc, h, tgt_in[:, t])
            outs.append(logit)
        return torch.stack(outs, dim=1)

    @torch.no_grad()
    def decode_greedy(self, x_single, max_len=30):
        self.eval()
        enc = self.encode(x_single)
        h = enc.mean(dim=1)
        inp = torch.tensor([self.bos], dtype=torch.long)
        out = []
        for _ in range(max_len):
            logit, h = self._step(enc, h, inp)
            nxt = int(logit.argmax(dim=1).item())
            if nxt == self.eos or nxt == 0:
                break
            out.append(nxt)
            inp = torch.tensor([nxt], dtype=torch.long)
        return out


def greedy(logits):
    idx = logits.argmax(axis=1)
    out = []; prev = -1
    for v in idx:
        v = int(v)
        if v != prev and v != 0:
            out.append(v)
        prev = v
    return out


def main():
    setup_log("train_continuous_m18")
    rows = read_csv_rows(M13 / "manifests" / "sequence_pools.csv")
    vocab = json.loads((M13 / "manifests" / "vocab.json").read_text(encoding="utf-8"))["tokens"]
    vocab_set = set(vocab)
    tok2id = {t: i + 1 for i, t in enumerate(vocab)}
    z = np.load(ROOT / "reports/experiments/M12_SEQUENTIAL_RECOVERY/features/m12_sequences_bodyrel90.npz", allow_pickle=True)
    feat = {str(s): np.asarray(x, dtype=np.float32) for s, x in zip(z["sample_ids"].astype(str), list(z["X"]))}

    def prep(split, mode):
        data = []
        for r in rows:
            if r["n_split"] != split or r["eligible_training_pool"] != "True":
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
            if x is None or len(x) < ctc_min_len(kept):
                continue
            data.append((r["sequence_id"], x, kept))
        return data

    train_data = prep("train", "complete")
    val_data = prep("validation", "complete")
    val_partial = prep("validation", "partial")
    print(f"complete train={len(train_data)} val={len(val_data)} val_partial={len(val_partial)} vocab={len(vocab)}", flush=True)
    all_frames = np.concatenate([d[1] for d in train_data], axis=0)
    mean = all_frames.mean(axis=0).astype(np.float32); std = all_frames.std(axis=0).astype(np.float32)

    def pad(seqs):
        mx = max(len(x) for x in seqs)
        X = np.zeros((len(seqs), mx, 90), dtype=np.float32); lens = []
        for i, x in enumerate(seqs):
            X[i, :len(x)] = ((x - mean) / (std + 1e-6)).astype(np.float32); lens.append(len(x))
        return torch.from_numpy(X), torch.tensor(lens, dtype=torch.long)

    def predict_all(model, data, kind="ctc"):
        model.eval(); refs, hyps = [], []
        with torch.no_grad():
            for s in range(0, len(data), 32):
                chunk = data[s:s + 32]
                Xb, lens = pad([c[1] for c in chunk])
                if kind == "seq2seq":
                    for i, (_sid, _x, tgt) in enumerate(chunk):
                        ids = model.decode_greedy(Xb[i:i + 1, :int(lens[i])])
                        hyp = [vocab[k - 1] for k in ids if 1 <= k <= len(vocab)]
                        refs.append(list(tgt)); hyps.append(hyp)
                    continue
                lg = model(Xb).cpu().numpy()
                for i, (_sid, _x, tgt) in enumerate(chunk):
                    hyp = [vocab[k - 1] for k in greedy(lg[i, :int(lens[i])]) if 1 <= k <= len(vocab)]
                    refs.append(list(tgt)); hyps.append(hyp)
        return refs, hyps

    results = []
    for exp, kind in [("m19_cont_conformer_ctc", "conformer"), ("m19_cont_cnnbilstm_ctc", "cnnbilstm"), ("m19_cont_seq2seq_attention", "seq2seq")]:
        run_dir = M19 / "runs" / exp; ckpt_dir = M19 / "checkpoints" / exp
        run_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(4242); np.random.seed(4242); torch.set_num_threads(1)
        if kind == "conformer":
            model = ConformerCTC(90, len(vocab) + 1)
        elif kind == "cnnbilstm":
            model = CnnBilstmCTC(90, len(vocab) + 1)
        elif kind == "seq2seq":
            model = Seq2SeqAttention(90, len(vocab))
        else:
            raise ValueError(kind)
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        np.savez(ckpt_dir / "scaler_train_only.npz", mean=mean, std=std, eps=np.float32(1e-6), fit_source="train_complete")
        write_json(ckpt_dir / "vocab.json", {"tokens": vocab})
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
        cfg = {"kind": kind, "arch": kind, "representation": "bodyrel90_variable", "epochs": EPOCHS, "patience": PATIENCE,
               "init_ssl": False, "n_parameters": n_parameters, "device": "cpu", "seed": 4242}
        write_json(ckpt_dir / "config.json", cfg)
        t_begin = time.time(); best_cer = float("inf"); best_epoch = 0; patience_left = PATIENCE; history = []
        epoch = 0
        for epoch in range(1, EPOCHS + 1):
            if (run_dir / "STOP").exists():
                break
            while (run_dir / "PAUSE").exists():
                time.sleep(1.0)
            model.train()
            rng = np.random.default_rng(4242 + epoch)
            perm = rng.permutation(len(train_data))
            tot = 0.0; seen = 0
            for s in range(0, len(perm), BATCH):
                batch = [train_data[i] for i in perm[s:s + BATCH]]
                Xb, lens = pad([b[1] for b in batch])
                if kind == "seq2seq":
                    V = len(vocab); BOS = V + 1; EOS = V + 2
                    tgt_in_seqs = [[BOS] + [tok2id[t] for t in b[2]] for b in batch]
                    tgt_out_seqs = [[tok2id[t] for t in b[2]] + [EOS] for b in batch]
                    mx = max(len(t) for t in tgt_in_seqs)
                    tin = np.zeros((len(batch), mx), dtype=np.int64); tout = np.zeros((len(batch), mx), dtype=np.int64)
                    for bi in range(len(batch)):
                        tin[bi, :len(tgt_in_seqs[bi])] = tgt_in_seqs[bi]
                        tout[bi, :len(tgt_out_seqs[bi])] = tgt_out_seqs[bi]
                    logits = model.forward_train(Xb, torch.from_numpy(tin))
                    loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                       torch.from_numpy(tout).reshape(-1), ignore_index=0)
                else:
                    targets, tlens = [], []
                    for _sid, _x, tgt in batch:
                        targets.extend(tok2id[t] for t in tgt); tlens.append(len(tgt))
                    logits = model(Xb)
                    lp = torch.log_softmax(logits, dim=2).transpose(0, 1)
                    loss = loss_fn(lp, torch.tensor(targets, dtype=torch.long), lens, torch.tensor(tlens, dtype=torch.long))
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite CTC loss")
                optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                tot += float(loss.item()) * len(batch); seen += len(batch)
            scheduler.step()
            refs, hyps = predict_all(model, val_data, kind=kind)
            cer_v, exact_v = cer_of(refs, hyps)
            rec = {"epoch": epoch, "train_loss": tot / max(1, seen), "val_loss": 0.0, "val_accuracy": exact_v,
                   "val_macro_f1": 0.0, "val_cer": cer_v, "val_exact": exact_v, "lr": float(optimizer.param_groups[0]["lr"])}
            history.append(rec)
            with open(run_dir / "history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if cer_v < best_cer - 1e-12:
                best_cer = cer_v; best_epoch = epoch; patience_left = PATIENCE
                torch.save({"experiment": exp, "kind": kind, "arch": kind, "dataset": "Aprendo+DGI156", "feature": "bodyrel90",
                            "tokens": vocab, "classes": vocab, "blank_id": 0, "n_classes": len(vocab) + 1, "n_tokens": len(vocab),
                            "n_features": 90, "n_best_epoch": epoch, "n_best_val_token_cer_complete": best_cer, "n_seed": 4242,
                            "n_parameters": n_parameters, "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED",
                            "alignment_status": "TECHNICAL_ALIGNMENT", "state_dict": model.state_dict(), "n_config": cfg,
                            "metadata": {"selection": "validation complete CER", "test_evaluated": False}}, ckpt_dir / "checkpoint_best.pt")
            else:
                patience_left -= 1
            payload = {"experiment": exp, "dataset": "dgi+aprendo", "branch": "LSP", "arch": kind, "profile": "standard",
                       "status": "training", "epoch": epoch, "epochs_total": EPOCHS, "n_parameters": n_parameters, "device": "cpu",
                       "seed": 4242, "best_epoch": best_epoch, "best_val_macro_f1": 0.0, "best_val_cer": best_cer,
                       "elapsed_s": time.time() - t_begin, "updated_at": now_iso(), "n_train": len(train_data), "n_val": len(val_data),
                       "error": None, "last": rec}
            if epoch > 1:
                per = payload["elapsed_s"] / (epoch - 1)
                payload["eta_s"] = per * (EPOCHS - epoch); payload["sec_per_epoch"] = per
            tmp = run_dir / "state.json.tmp"; tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"); tmp.replace(run_dir / "state.json")
            if epoch == 1 or epoch % 10 == 0:
                print(f"{exp} epoch {epoch} loss={rec['train_loss']:.3f} val_cer={cer_v:.4f} exact={exact_v:.2f}", flush=True)
            if patience_left <= 0:
                break
        # secondary filtered val at best
        ck = torch.load(ckpt_dir / "checkpoint_best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        refs_p, hyps_p = predict_all(model, val_partial, kind=kind)
        cer_p, exact_p = cer_of(refs_p, hyps_p)
        metrics = {"experiment": exp, "dataset": "Aprendo+DGI156", "branch": "LSP", "arch": kind, "kind": kind, "feature": "bodyrel90",
                   "representation": "bodyrel90_variable", "n_tokens_vocab": len(vocab), "n_classes_ctc_with_blank": len(vocab) + 1, "n_classes": len(vocab),
                   "n_features": 90, "n_train_sequences_used": len(train_data), "n_validation_complete_used": len(val_data),
                   "n_validation_partial_used_secondary": len(val_partial), "n_test_sequences_used": 0,
                   "n_epochs": EPOCHS, "n_epochs_run": epoch, "n_best_epoch": best_epoch,
                   "n_best_val_token_cer_complete": best_cer, "val_token_cer_complete_at_best": best_cer,
                   "val_exact_match_rate_complete_at_best": exact_v if epoch == best_epoch else None,
                   "val_token_cer_filtered_secondary_at_best": cer_p, "val_exact_match_rate_filtered_secondary": exact_p,
                   "n_duration_seconds": time.time() - t_begin, "n_parameters": n_parameters, "n_seed": 4242,
                   "n_checkpoint": f"checkpoints/{exp}/checkpoint_best.pt", "n_scaler": f"checkpoints/{exp}/scaler_train_only.npz",
                   "n_vocab": f"checkpoints/{exp}/vocab.json", "n_label_verified": False, "label_status": "PROVISIONAL_UNVERIFIED",
                   "alignment_status": "TECHNICAL_ALIGNMENT", "n_language": "LSP", "n_test_evaluated": False,
                   "n_discard_original": 0, "n_model_version": "M19", "n_version": "M19", "n_config": cfg,
                   "n_state": "VALIDATED_CANDIDATE", "n_metric_split": "validation_complete_refs"}
        write_json(ckpt_dir / "metrics.json", metrics)
        write_csv(ckpt_dir / "training_history.csv", history)
        results.append({"experiment": exp, "kind": kind, "best_val_cer_complete": best_cer, "best_epoch": best_epoch, "epochs_run": epoch,
                        "val_cer_filtered_secondary": cer_p, "n_parameters": n_parameters, "seconds": time.time() - t_begin})
        print(f"done {exp} best_val_cer={best_cer:.4f}@{best_epoch} filtered={cer_p:.4f}", flush=True)
    write_json(M19 / "results" / "continuous_candidates.json", {"candidates": results})
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
