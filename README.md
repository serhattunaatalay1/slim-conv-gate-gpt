# SlimConvGateGPT

[English](README.md) | [Türkçe](README.tr.md) | [Deutsch](README.de.md) | [中文](README.zh.md)

Lightweight causal convolutional augmentations for tokenizer-free (byte-level) Transformer language models, benchmarked on `enwik8` (Wikipedia 100 MB raw bytes) against a modernized 2026 Transformer baseline (`RoPE`, `QK-Norm`, `RMSNorm`, `ReLU^2`, Layer-0 Value-Residual, `Muon`).

## Overview

Byte-level Transformers expend early attention capacity learning local byte-to-morpheme groupings. `SlimConvGateGPT` adds `+0.51%` parameters (`10.87M` vs `10.81M`) via:

1. Identity-initialized causal depthwise 1D convolutions (`k=4`, dilations `[1, 2, 4, 1, 2, 1]` across 6 layers) on QKV projections.
2. A causal depthwise 1D convolution (`k=3`) inside the `ReLU^2` MLP hidden layer (`4d` channels, `4,608` params/layer).
3. U-Net cross-layer skips (`enc -> dec`), embedding residual injection, zero-initialized residual projections, and logit soft-capping (`30 * tanh(z / 30)`).

![Architecture](assets/architecture.svg)

## Results

All GPU runs were executed on a single NVIDIA T4 (`B=32`, `T=256`, `vocab=256`, `90M` train / `5M` val bytes) with identical initialization, identical batches, and the `Muon` optimizer (`lr=0.02` on internal 2D weights, `AdamW 3e-3` on embeddings, LM head, and 1D parameters). At 400 steps the model sees `< 4%` of one epoch.

![enwik8 Benchmarks](assets/benchmark_enwik8.svg)

| Regime | Model | Params | Steps | Val Loss | Val BPC |
|---|---|---:|---:|---:|---:|
| Equal time (60s, cuDNN, 3 seeds) | ModernGPT 2026 | 10.81M | 397 | 1.4791 ± 0.0055 | 2.134 ± 0.008 |
| Equal time (60s, cuDNN, 3 seeds) | SlimConvGateGPT (cuDNN) | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| Equal time (60s, **Triton v2**) | ModernGPT 2026 | 10.81M | 398 | 1.4853 | 2.143 |
| Equal time (60s, **Triton v2**) | **SlimConvGateGPT-Triton** | 10.87M | **362** | **1.4821** | **2.138** |
| Equal time (90s, 3 seeds) | ModernGPT 2026 | 10.81M | 608 | 1.4648 ± 0.0313 | 2.113 ± 0.045 |
| Equal time (90s, cuDNN, 3 seeds) | SlimConvGateGPT (cuDNN) | 10.87M | 356 | 1.4401 ± 0.0023 | 2.078 ± 0.003 |
| Equal time (90s, **Triton v2**, `lr=0.012`) | **SlimConvGateGPT-Triton** | 10.87M | **521** | **1.4113** | **2.036** |
| Matched steps (400) | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| Matched steps (400) | **DeepConvGateGPT-v1** | 10.88M | 400 | **1.4137** | **2.040** |

### Observations and Limitations

- **Fused Triton kernel eliminates the 60s crossover:** Replacing PyTorch `nn.Conv1d` (which required 48 `[B, T, C] <-> [B, C, T]` transposes per step) with our custom zero-transpose Triton kernel ([triton_conv.py](triton_conv.py), numerically verified to `2.38e-7` forward / `7.63e-6` backward) speeds up end-to-end training by **1.60x** (`264 ms/step -> 165.7 ms/step`, only `+9.8%` over `ModernGPT 2026`'s `150.8 ms/step`), allowing `SlimConvGateGPT-Triton` to beat `ModernGPT 2026` even at 60s (`2.138` vs `2.143 BPC`).
- **90s equal time (3 seeds) & stability:** `SlimConvGateGPT` outperforms `ModernGPT 2026` in both mean BPC (`2.078 ± 0.003` vs `2.113 ± 0.045`, `-0.035 BPC`) and cross-seed stability (`13.6x` lower standard deviation: `±0.0023` vs `±0.0313`), while using 41% fewer steps (`356` vs `608`).
- **Negative control (GPT-2 BPE):** On GPT-2 BPE subword tokens (`19.6M` params, `tiktoken`), the convolutional variant underperformed `ModernGPT 2026` (`4.6395` vs `4.6106` Val Loss). The gain is specific to byte-level modeling.
- **Scale & Methodological Caveats (important):**
  - *Baseline confound:* In the table above, zero-initialized residual projections and logit soft-capping (`30 * tanh(z / 30)`) were applied only to `SlimConvGateGPT`, not `ModernGPT 2026`. Use `python3 reproduce_enwik8.py --fair-baseline` for a matched-stabilization ablation.
  - *Statistical significance & LR tuning:* The 3-seed 90s cuDNN difference has Welch $p \approx 0.30$ ($n=3$), and the `2.036` BPC Triton v2 row (`lr=0.012`) is a single-seed run without a matched `lr=0.012` sweep on `ModernGPT 2026`.
  - *Short horizon & partial validation:* All runs see `< 6%` of one `enwik8` epoch (`10.8M` params, T4 GPU) and evaluate on a 50-batch sample (`409.6K` bytes) by default (pass `--full-val` for the full 5M validation set). Full-epoch convergence and `100M+` scaling remain open.

## Reproduction

Requires PyTorch with CUDA (tested on Google Colab T4). Automatically downloads `enwik8.zip`.

```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```

Technical note (LaTeX): [paper.tex](paper.tex).

## License

MIT. See [LICENSE](LICENSE).
