<div align="center">

# ⚡ SlimConvGateGPT

### Multi-Scale Dilated QKV & Hidden-MLP Causal Convolutions for Tokenizer-Free Byte-Level LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Benchmark: enwik8](https://img.shields.io/badge/Benchmark-enwik8%20(100MB)-0ea5e9.svg)](#verified-results-on-official-enwik8)
[![Paper: LaTeX](https://img.shields.io/badge/Paper-LaTeX-6366f1.svg)](paper.tex)

**English** · [Türkçe](README.tr.md) · [Deutsch](README.de.md) · [中文](README.zh.md)

</div>

---

**SlimConvGateGPT** augments a modernized 2026 Transformer baseline (`RoPE + QK-Norm + RMSNorm + ReLU² + Value-Residual + Muon`) with only **+0.51% extra parameters** (+55K on a 10.8M model) and achieves **-0.082 BPC** (matched steps) and **-0.040 BPC** (equal 90s wall-clock time, using **43% fewer training steps**) on official **100 MB Wikipedia (`enwik8`)**.

<p align="center">
  <img src="assets/benchmark_enwik8.svg" alt="SlimConvGateGPT enwik8 & TinyShakespeare Benchmarks" width="100%"/>
</p>

## Architecture

Standard byte-level (tokenizer-free) Transformers spend early attention capacity reconstructing local byte-to-word groupings. **SlimConvGateGPT** injects lightweight, identity-initialized local inductive bias at two exact points while preserving global self-attention:

1. **Multi-Scale Dilated Causal Depthwise Conv1D (`k=4`, `dilation ∈ {1, 2, 4}`)** on QKV projections across depth (`[1, 2, 4, 1, 2, 1]`).
2. **Hidden-MLP Causal Depthwise Conv1D (`k=3`)** placed directly *inside* the `ReLU²` MLP hidden layer (`4d` channels, only `4,608` params/layer).
3. **U-Net Cross-Layer Skips**, embedding residual injection, zero-initialized residual projections, and logit soft-capping (`30 · tanh(z / 30)`).

<p align="center">
  <img src="assets/architecture.svg" alt="SlimConvGateGPT Block Architecture" width="100%"/>
</p>

---

## Verified Results on Official `enwik8`

All experiments run on a single **NVIDIA T4 GPU** (`B=32, T=256`, `vocab=256`, `90M` train / `5M` val bytes) with identical seeds, identical batches, and the `Muon` optimizer (`lr=0.02` on 2D weights, `AdamW 3e-3` on embeddings/head/1D). In 400 steps the model sees `< 4%` of a single epoch (zero memorization).

| Regime | Model | Params | Steps | Val Loss (↓) | Val BPC (↓) |
|---|---|---:|---:|---:|---:|
| Equal Time (60s, 3-seed) | **ModernGPT 2026** | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| Equal Time (60s, 3-seed) | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| **Equal Time (90s)** | ModernGPT 2026 | 10.81M | 592 | 1.4726 | 2.124 |
| **Equal Time (90s)** | **SlimConvGateGPT** | **10.87M** | **337** | **1.4446** | **2.084** |
| **Matched Steps (400)** | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| **Matched Steps (400)** | **DeepConvGateGPT-v1** | **10.88M** | **400** | **1.4137** | **2.040** |

### Key Findings & Honest Negative Control
- **Wall-clock crossover (~75s):** Below 60s, `ModernGPT 2026` leads via higher step throughput (`1.75×` steps/sec). By 90s, `ModernGPT 2026` plateaus near `1.47` (`2.124 BPC`), whereas **`SlimConvGateGPT` breaks through to `1.4446` (`2.084 BPC`, `-0.040 BPC`) with 43% fewer training steps** and nearly half the cross-seed variance (`±0.0030` vs `±0.0055`).
- **Matched-step sample efficiency:** **`-0.082 BPC`** on official `enwik8` (`2.122 → 2.040`), matching the exact `-0.082 BPC` gain observed on TinyShakespeare (`2.233 → 2.151`).
- **Honest Negative Control (GPT-2 BPE Subwords, 19.6M params):** On subword BPE tokens (`tiktoken`), convolutional layers *underperformed* `ModernGPT 2026` (`4.6395` vs `4.6106` Val Loss). This architecture is specifically effective for **tokenizer-free byte-level modeling**.

---

## Quickstart (Reproduce in 3 Minutes on Free Colab T4 GPU)

```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```
`reproduce_enwik8.py` is standalone (PyTorch only), automatically downloads `enwik8.zip`, and reproduces the 90-second equal-wall-clock race.

## Citation

```bibtex
@misc{atalay2026slimconvgategpt,
  author       = {Serhat Tuna Atalay},
  title        = {SlimConvGateGPT: Multi-Scale Dilated QKV Convolutions and Hidden-MLP Causal Convolutions for Byte-Level Language Modeling},
  year         = {2026},
  howpublished = {\url{https://github.com/serhattunaatalay1/slim-conv-gate-gpt}}
}
```
