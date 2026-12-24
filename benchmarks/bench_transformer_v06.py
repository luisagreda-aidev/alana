"""Control 4 (Salto C): Causal Byte-Level Mini-Transformer (PyTorch GPT) trained from scratch
on the EXACT same raw UTF-8 bytes as ALANA 0.6.
Measures exact BPB, selective BPB @80%, exact theoretical FLOPs/byte, single-core CPU latency,
parameter count, and model footprint for the Pareto frontier table!
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ctx_len: int, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.register_buffer("mask", torch.tril(torch.ones(ctx_len, ctx_len)).view(1, 1, ctx_len, ctx_len))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.training and self.dropout > 0:
            att = F.dropout(att, p=self.dropout)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ctx_len: int, dropout: float = 0.05):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttn(d_model, n_heads, ctx_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ByteGPT(nn.Module):
    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 4, ctx_len: int = 128):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.ctx_len = ctx_len
        self.tok_emb = nn.Embedding(256, d_model)
        self.pos_emb = nn.Embedding(ctx_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, ctx_len) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def exact_flops_per_byte(model: ByteGPT) -> int:
    # Exact autoregressive forward FLOPs per generated/scored byte (with KV cache of length ctx_len/2 average):
    # Linear projections (2 * non-emb params + 2 * d_model * 256 output head) + Attention QK/AV (4 * L * ctx * d)
    n_params = sum(p.numel() for p in model.parameters())
    linear_flops = 2 * n_params
    attn_flops = 4 * model.n_layers * model.ctx_len * model.d_model
    return int(linear_flops + attn_flops)


def evaluate_gpt(model: ByteGPT, test_bytes: bytes, max_eval_bytes: int = 200_000):
    model.eval()
    arr = np.frombuffer(test_bytes[:max_eval_bytes], dtype=np.uint8).astype(np.int64)
    n = len(arr)
    ctx = model.ctx_len
    stride = ctx // 2

    losses = []
    entropies = []
    with torch.no_grad():
        # Batched sliding window evaluation (exact causal context up to ctx bytes)
        starts = list(range(0, max(1, n - 1), stride))
        bs = 32
        for b0 in range(0, len(starts), bs):
            batch_starts = starts[b0 : b0 + bs]
            xs, ys, keep_masks = [], [], []
            for s in batch_starts:
                # For s == 0, score positions 0..min(ctx-1, n-1); for s > 0, score only second half [stride..end]
                end = min(s + ctx + 1, n)
                seq = arr[s:end]
                if len(seq) < 2:
                    continue
                pad_len = (ctx + 1) - len(seq)
                if pad_len > 0:
                    seq = np.pad(seq, (0, pad_len), constant_values=0)
                xs.append(seq[:-1])
                ys.append(seq[1:])
                m = np.zeros(ctx, dtype=bool)
                valid_len = (end - s) - 1
                lo = 0 if s == 0 else (ctx - stride)
                if s > 0 and valid_len <= lo:
                    lo = 0
                m[lo:valid_len] = True
                keep_masks.append(m)
            if not xs:
                continue
            xt = torch.tensor(np.array(xs), dtype=torch.long)
            yt = torch.tensor(np.array(ys), dtype=torch.long)
            logits = model(xt)
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            ent = -(probs * (logp / math.log(2.0))).sum(dim=-1).numpy()
            nll_bits = (-logp.gather(-1, yt.unsqueeze(-1)).squeeze(-1) / math.log(2.0)).numpy()
            for bi, m in enumerate(keep_masks):
                losses.append(nll_bits[bi][m])
                entropies.append(ent[bi][m])

    all_losses = np.concatenate(losses)
    all_ent = np.concatenate(entropies)
    bpb = float(all_losses.mean())
    # Selective BPB @80%: keep 80% lowest-entropy (highest confidence) bytes
    order = np.argsort(all_ent)
    k80 = max(1, int(round(len(all_losses) * 0.80)))
    bpb_sel80 = float(all_losses[order[:k80]].mean())

    # True single-core autoregressive streaming latency (1 token step with ctx window, 1 thread)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    sample_x = torch.tensor(arr[:ctx].reshape(1, ctx), dtype=torch.long)
    with torch.no_grad():
        for _ in range(5):
            _ = model(sample_x)
        t0 = time.perf_counter()
        n_rep = 80
        for _ in range(n_rep):
            _ = model(sample_x)
        dt = time.perf_counter() - t0
    torch.set_num_threads(prev_threads)
    # 1 forward over ctx=128 processes 128 parallel bytes in prefill or 1 autoregressive byte without KV cache:
    us_per_byte_autoregressive = (dt / n_rep) * 1e6
    us_per_byte_batched = (dt / (n_rep * ctx)) * 1e6
    return {
        "eval_bytes": int(len(all_losses)),
        "bpb": round(bpb, 5),
        "bpb_sel80": round(bpb_sel80, 5),
        "us_per_byte_1core_ar": round(us_per_byte_autoregressive, 2),
        "us_per_byte_1core_chunk": round(us_per_byte_batched, 2),
        "bps_1core_ar": round(1e6 / max(us_per_byte_autoregressive, 0.1), 1),
        "bps_1core_chunk": round(1e6 / max(us_per_byte_batched, 0.1), 1),
    }


def train_and_eval(name: str, train_path: Path, test_paths: list[tuple[str, Path]], out_json: Path, steps: int = 1200):
    torch.manual_seed(1729)
    np.random.seed(1729)
    torch.set_num_threads(8)

    tr_bytes = train_path.read_bytes()
    tr_arr = np.frombuffer(tr_bytes, dtype=np.uint8).astype(np.int64)
    ctx = 128
    bs = 32
    model = ByteGPT(d_model=192, n_layers=4, n_heads=4, ctx_len=ctx)
    n_params = sum(p.numel() for p in model.parameters())
    flops_b = exact_flops_per_byte(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    print(
        f"=== ByteGPT Control [{name}] | params={n_params:,} ({n_params*4/1e6:.2f} MB fp32) | "
        f"FLOPs/B={flops_b:,} | train={len(tr_bytes):,} B | steps={steps} ==="
    )
    t0 = time.perf_counter()
    model.train()
    rng = np.random.default_rng(1729)
    max_start = len(tr_arr) - ctx - 1
    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=bs)
        x = np.stack([tr_arr[s : s + ctx] for s in starts])
        y = np.stack([tr_arr[s + 1 : s + ctx + 1] for s in starts])
        xt = torch.from_numpy(x)
        yt = torch.from_numpy(y)
        logits = model(xt)
        loss = F.cross_entropy(logits.view(-1, 256), yt.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 300 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | train_bpb={loss.item()/math.log(2):.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    train_secs = time.perf_counter() - t0
    results = {
        "corpus": name,
        "model": "ByteGPT-4L-192d-fp32",
        "params": n_params,
        "model_fp32_mb": round(n_params * 4 / (1024 * 1024), 3),
        "flops_per_byte": flops_b,
        "train_bytes": len(tr_bytes),
        "train_steps": steps,
        "tokens_seen": steps * bs * ctx,
        "train_secs": round(train_secs, 2),
        "splits": {},
    }
    for sp_name, tp in test_paths:
        ev = evaluate_gpt(model, tp.read_bytes(), max_eval_bytes=250_000)
        results["splits"][sp_name] = ev
        print(
            f"  [ByteGPT {sp_name}] BPB={ev['bpb']:.4f} (sel80={ev['bpb_sel80']:.4f}) | "
            f"1-core AR={ev['us_per_byte_1core_ar']:.0f} us/B ({ev['bps_1core_ar']:.0f} B/s) | "
            f"chunk={ev['us_per_byte_1core_chunk']:.1f} us/B"
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Usage: bench_transformer_v06.py <name> <train_file> <out_json> <steps> <split1:path1> [<split2:path2> ...]
    name = sys.argv[1]
    train_p = Path(sys.argv[2])
    out_j = Path(sys.argv[3])
    steps = int(sys.argv[4])
    splits = []
    for arg in sys.argv[5:]:
        sn, sp = arg.split("=", 1)
        splits.append((sn, Path(sp)))
    train_and_eval(name, train_p, splits, out_j, steps=steps)
