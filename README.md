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
| Equal time (60s, 3 seeds) | ModernGPT 2026 | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| Equal time (60s, 3 seeds) | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| Equal time (90s) | ModernGPT 2026 | 10.81M | 592 | 1.4726 | 2.124 |
| Equal time (90s) | **SlimConvGateGPT** | 10.87M | 337 | **1.4446** | **2.084** |
| Matched steps (400) | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| Matched steps (400) | **DeepConvGateGPT-v1** | 10.88M | 400 | **1.4137** | **2.040** |

### Observations and Limitations

- **Wall-clock crossover (~75s):** Under 60s, `ModernGPT 2026` leads due to higher step throughput (`1.75x` steps/sec). By 90s, `ModernGPT 2026` plateaus near `1.47` (`2.124 BPC`), while `SlimConvGateGPT` reaches `1.4446` (`2.084 BPC`) in 43% fewer steps (`337` vs `592`).
- **Negative control (GPT-2 BPE):** On GPT-2 BPE subword tokens (`19.6M` params, `tiktoken`), the convolutional variant underperformed `ModernGPT 2026` (`4.6395` vs `4.6106` Val Loss). The gain is specific to byte-level modeling.
- **Scale:** Current measurements are at `10.8M` parameters on a single T4 GPU. Scaling to `100M+` with fused Triton kernels (removing `transpose` overhead around `Conv1d`) remains open.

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
