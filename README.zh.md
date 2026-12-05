<div align="center">

# ⚡ SlimConvGateGPT

### 面向无分词器（Byte-Level）大语言模型的多尺度空洞 QKV 与隐藏层 MLP 因果卷积架构

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Benchmark: enwik8](https://img.shields.io/badge/Benchmark-enwik8%20(100MB)-0ea5e9.svg)](#官方-enwik8-基准测试结果)
[![Paper: LaTeX](https://img.shields.io/badge/Paper-LaTeX-6366f1.svg)](paper.tex)

[English](README.md) · [Türkçe](README.tr.md) · [Deutsch](README.de.md) · **中文**

</div>

---

**SlimConvGateGPT** 在现代化 2026 Transformer 基线（`RoPE + QK-Norm + RMSNorm + ReLU² + Value-Residual + Muon`）基础上仅增加 **+0.51% 参数量**（10.8M 模型中仅 +55K），在官方 **100 MB 维基百科（`enwik8`）** 基准上取得显著提升：
- **相同步数（400 步）：** **`-0.082 BPC`**（`2.122 → 2.040 BPC`）
- **相同墙钟时间（NVIDIA T4 GPU 90 秒）：** **`-0.040 BPC`**（`2.124 → 2.084 BPC`），且训练步数减少 **43%**（`337` vs `592`）。

<p align="center">
  <img src="assets/benchmark_enwik8.svg" alt="SlimConvGateGPT 基准测试" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture.svg" alt="SlimConvGateGPT 架构图" width="100%"/>
</p>

## 官方 `enwik8` 基准测试结果

| 评测设置 | 模型 | 参数量 | 步数 | Val Loss (↓) | Val BPC (↓) |
|---|---|---:|---:|---:|---:|
| 60 秒等时（3 种子） | **ModernGPT 2026** | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| 60 秒等时（3 种子） | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| **90 秒等时** | ModernGPT 2026 | 10.81M | 592 | 1.4726 | 2.124 |
| **90 秒等时** | **SlimConvGateGPT** | **10.87M** | **337** | **1.4446** | **2.084** |
| **400 步等数据** | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| **400 步等数据** | **DeepConvGateGPT-v1** | **10.88M** | **400** | **1.4137** | **2.040** |

*诚实的负面控制实验：* 在 GPT-2 BPE 子词分词（19.6M 参数）上，卷积变体略逊于 `ModernGPT 2026`（`4.6395` vs `4.6106`）。该架构专为 **无分词器（Byte-Level）字节级语言建模** 设计。

## 快速复现（免费 Colab T4 GPU，3 分钟）
```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```
