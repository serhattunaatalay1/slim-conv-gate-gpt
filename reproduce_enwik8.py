#!/usr/bin/env python3
"""Standalone Reproducible Script for SlimConvGateGPT vs ModernGPT 2026 on Official enwik8.

Run in Google Colab (T4 GPU) or any CUDA PyTorch environment:
    python3 reproduce_enwik8.py

Reproduces the 90-second equal-wall-clock race on official 100 MB Wikipedia enwik8.
"""

import argparse
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda and torch.cuda.is_bf16_supported() else G.float()
    trans = X.size(0) > X.size(1)
    if trans:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if trans else X).to(G.dtype)


class MuonHybrid(torch.optim.Optimizer):
    def __init__(self, params_2d, params_other, lr=0.02, adam_lr=3e-3, mu=0.95, wd=0.01):
        self.adam_opt = torch.optim.AdamW(params_other, lr=adam_lr, betas=(0.9, 0.99), weight_decay=wd)
        super().__init__(list(params_2d), dict(lr=lr, mu=mu, wd=wd))

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        self.adam_opt.zero_grad(set_to_none=set_to_none)

    def set_lr(self, muon_lr, adam_lr):
        for g in self.param_groups:
            g["lr"] = muon_lr
        for g in self.adam_opt.param_groups:
            g["lr"] = adam_lr

    @torch.no_grad()
    def step(self):
        self.adam_opt.step()
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["mu"], group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(g)
                m = st["m"]
                m.mul_(mu).add_(g)
                orth = newton_schulz_5(g + mu * m)
                aspect = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                p.mul_(1.0 - lr * wd).add_(orth, alpha=-lr * aspect)


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


def apply_rope(x):
    _, _, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), freqs)
    cos, sin = ang.cos()[None, None].to(x.dtype), ang.sin()[None, None].to(x.dtype)
    return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], dim=-1)


class FastCuDNNConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x):
        T = x.size(1)
        return self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2)


class ModernBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, zero_init=False):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)
        self.v_lam = nn.Parameter(torch.tensor(0.0 if zero_init else 0.5))
        if zero_init:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.fc2.weight)

    def forward(self, x, v0=None):
        B, T, C = x.shape
        q, k, v = self.qkv(rms_norm(x)).chunk(3, dim=-1)
        if v0 is None:
            v0 = v
        else:
            lam = torch.sigmoid(self.v_lam)
            v = (1.0 - lam) * v + lam * v0
        q = apply_rope(rms_norm(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)))
        k = apply_rope(rms_norm(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)))
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        return x + self.fc2(F.relu(self.fc1(rms_norm(x))).square()), v0


class ModernGPT(nn.Module):
    def __init__(self, vocab=256, d_model=384, n_heads=6, n_layers=6, fair_stabilization=False):
        super().__init__()
        self.fair_stabilization = fair_stabilization
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([ModernBlock(d_model, n_heads, zero_init=fair_stabilization) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab, bias=False)
        if fair_stabilization:
            nn.init.zeros_(self.head.weight)

    def forward(self, idx, targets=None):
        x, v0 = rms_norm(self.tok_emb(idx)), None
        for blk in self.blocks:
            x, v0 = blk(x, v0)
        logits = self.head(rms_norm(x))
        if self.fair_stabilization:
            logits = 30.0 * torch.tanh(logits / 30.0)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def split_params(self):
        p2d = [p for n, p in self.named_parameters() if p.ndim == 2 and "blocks." in n]
        other = [p for n, p in self.named_parameters() if not (p.ndim == 2 and "blocks." in n)]
        return p2d, other


class SlimConvBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, dilation=1):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.qkv_conv = FastCuDNNConv(3 * d_model, kernel_size=4, dilation=dilation)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.hidden_conv = FastCuDNNConv(4 * d_model, kernel_size=3, dilation=1)
        self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)
        self.v_lam = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x, v0=None):
        B, T, C = x.shape
        q, k, v = self.qkv_conv(self.qkv(rms_norm(x))).chunk(3, dim=-1)
        if v0 is None:
            v0 = v
        else:
            lam = torch.sigmoid(self.v_lam)
            v = (1.0 - lam) * v + lam * v0
        q = apply_rope(rms_norm(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)))
        k = apply_rope(rms_norm(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)))
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h = self.hidden_conv(self.fc1(rms_norm(x)))
        return x + self.fc2(F.relu(h).square()), v0


class SlimConvGateGPT(nn.Module):
    def __init__(self, vocab=256, d_model=384, n_heads=6, n_layers=6):
        super().__init__()
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab, d_model)
        dilations = [1, 2, 4, 1, 2, 1]
        self.blocks = nn.ModuleList([SlimConvBlock(d_model, n_heads, dilations[i]) for i in range(n_layers)])
        self.skip_w = nn.Parameter(torch.zeros(n_layers // 2))
        self.emb_lam = nn.Parameter(torch.full((n_layers,), 0.05))
        self.head = nn.Linear(d_model, vocab, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, idx, targets=None):
        x0 = rms_norm(self.tok_emb(idx))
        x, v0, skips, half = x0, None, [], self.n_layers // 2
        for i, blk in enumerate(self.blocks):
            x = x + self.emb_lam[i] * x0
            if i >= half:
                x = x + self.skip_w[self.n_layers - 1 - i] * skips[self.n_layers - 1 - i]
            x, v0 = blk(x, v0)
            if i < half:
                skips.append(x)
        logits = 30.0 * torch.tanh(self.head(rms_norm(x)) / 30.0)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def split_params(self):
        p2d = [p for n, p in self.named_parameters() if p.ndim == 2 and "blocks." in n]
        other = [p for n, p in self.named_parameters() if not (p.ndim == 2 and "blocks." in n)]
        return p2d, other


def load_enwik8():
    p = Path("enwik8")
    if not p.exists():
        z = Path("enwik8.zip")
        if not z.exists():
            urllib.request.urlretrieve("http://mattmahoney.net/dc/enwik8.zip", z)
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(".")
    data = torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.uint8).to(torch.long)
    return data[:90_000_000], data[90_000_000:95_000_000]


@torch.no_grad()
def evaluate(model, val_data, device, n_batches=50, full_val=False):
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    tot, count = 0.0, 0
    if full_val:
        seq_len = 256
        n_seqs = (len(val_data) - 1) // seq_len
        for start in range(0, n_seqs, 32):
            end = min(start + 32, n_seqs)
            xs = [val_data[s * seq_len : (s + 1) * seq_len] for s in range(start, end)]
            ys = [val_data[s * seq_len + 1 : (s + 1) * seq_len + 1] for s in range(start, end)]
            x, y = torch.stack(xs).to(device), torch.stack(ys).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(x, y)
            tot += loss.item() * (end - start)
            count += (end - start)
    else:
        g = torch.Generator().manual_seed(9999)
        for _ in range(n_batches):
            ix = torch.randint(0, len(val_data) - 257, (32,), generator=g)
            x = torch.stack([val_data[i:i+256] for i in ix]).to(device)
            y = torch.stack([val_data[i+1:i+257] for i in ix]).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(x, y)
            tot += loss.item()
            count += 1
    model.train()
    return tot / max(1, count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=90.0)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fair-baseline", action="store_true",
                        help="Enable zero-init + logit soft-capping on ModernGPT for apples-to-apples ablation")
    parser.add_argument("--full-val", action="store_true",
                        help="Evaluate on the entire 5M validation split instead of 50 random batches")
    args, _ = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    tr, va = load_enwik8()
    print(f"Device={device} (amp={amp_dtype if device.type=='cuda' else 'fp32'}) | enwik8 {args.budget:.0f}s Race | fair_baseline={args.fair_baseline}")
    models = [
        ("ModernGPT 2026 ", lambda: ModernGPT(fair_stabilization=args.fair_baseline)),
        ("SlimConvGateGPT", SlimConvGateGPT),
    ]
    for name, builder in models:
        torch.manual_seed(args.seed)
        m = builder().to(device)
        opt = MuonHybrid(*m.split_params(), lr=args.lr, adam_lr=3e-3, wd=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        bg = torch.Generator().manual_seed(2026)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0, steps = time.time(), 0
        while time.time() - t0 < args.budget:
            ix = torch.randint(0, len(tr) - 257, (32,), generator=bg)
            x = torch.stack([tr[i:i+256] for i in ix]).to(device)
            y = torch.stack([tr[i+1:i+257] for i in ix]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = m(x, y)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt.adam_opt)
                inv_scale = 1.0 / scaler.get_scale()
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            p.grad.mul_(inv_scale)
                all_finite = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
                if all_finite:
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    decay = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (time.time() - t0) / args.budget)))
                    opt.set_lr(args.lr * decay, 3e-3 * decay)
                    opt.step()
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                decay = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (time.time() - t0) / args.budget)))
                opt.set_lr(args.lr * decay, 3e-3 * decay)
                opt.step()
            steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        vl = evaluate(m, va, device, full_val=args.full_val)
        n_p = sum(p.numel() for p in m.parameters())
        print(f"{name} | Steps={steps:4d} | Params={n_p:,} | ValLoss={vl:.4f} | BPC={vl/math.log(2):.3f}")


if __name__ == "__main__":
    main()
