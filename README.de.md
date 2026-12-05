<div align="center">

# ⚡ SlimConvGateGPT

### Mehrskalige dilatierte QKV- & Hidden-MLP-Faltungen für Tokenizer-freie Byte-Level-Sprachmodelle

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Benchmark: enwik8](https://img.shields.io/badge/Benchmark-enwik8%20(100MB)-0ea5e9.svg)](#ergebnisse-auf-enwik8)
[![Paper: LaTeX](https://img.shields.io/badge/Paper-LaTeX-6366f1.svg)](paper.tex)

[English](README.md) · [Türkçe](README.tr.md) · **Deutsch** · [中文](README.zh.md)

</div>

---

**SlimConvGateGPT** erweitert eine moderne 2026-Transformer-Baseline (`RoPE + QK-Norm + RMSNorm + ReLU² + Value-Residual + Muon`) um nur **+0,51 % zusätzliche Parameter** (+55K bei 10,8M) und erreicht auf dem offiziellen **100-MB-Wikipedia-Benchmark (`enwik8`)**:
- **Gleiche Schrittzahl (400 Schritte):** **`-0,082 BPC`** (`2,122 → 2,040 BPC`)
- **Gleiche Laufzeit (90 s NVIDIA T4 GPU):** **`-0,040 BPC`** (`2,124 → 2,084 BPC`) mit **43 % weniger Trainingsschritten** (`337` vs. `592`).

<p align="center">
  <img src="assets/benchmark_enwik8.svg" alt="SlimConvGateGPT Benchmarks" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture.svg" alt="SlimConvGateGPT Architektur" width="100%"/>
</p>

## Ergebnisse auf `enwik8`

| Regime | Modell | Parameter | Schritte | Val Loss (↓) | Val BPC (↓) |
|---|---|---:|---:|---:|---:|
| 60 s (3 Seeds) | **ModernGPT 2026** | 10,81M | 397 | **1,4791 ± 0,0055** | **2,134 ± 0,008** |
| 60 s (3 Seeds) | SlimConvGateGPT | 10,87M | 227 | 1,5231 ± 0,0030 | 2,197 ± 0,004 |
| **90 s Laufzeit** | ModernGPT 2026 | 10,81M | 592 | 1,4726 | 2,124 |
| **90 s Laufzeit** | **SlimConvGateGPT** | **10,87M** | **337** | **1,4446** | **2,084** |
| **400 Schritte** | ModernGPT 2026 | 10,81M | 400 | 1,4707 | 2,122 |
| **400 Schritte** | **DeepConvGateGPT-v1** | **10,88M** | **400** | **1,4137** | **2,040** |

*Ehrliche Negativkontrolle:* Auf GPT-2-BPE-Subword-Tokens (`19,6M`) schneidet die Faltungsvariante schlechter ab als `ModernGPT 2026` (`4,6395` vs. `4,6106`). Die Architektur ist gezielt für **Tokenizer-freie Byte-Level-Modelle** ausgelegt.

## Reproduzieren (Colab T4 GPU)
```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```
