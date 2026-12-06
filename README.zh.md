# SlimConvGateGPT

[English](README.md) | [Türkçe](README.tr.md) | [Deutsch](README.de.md) | [中文](README.zh.md)

面向无分词器（Byte-Level）Transformer 语言模型的轻量级因果卷积增强，在官方 `enwik8`（100 MB 维基百科字节数据）上与 2026 Transformer 基线（`RoPE`、`QK-Norm`、`RMSNorm`、`ReLU^2`、Value-Residual、`Muon`）对比评测。

![Benchmarks](assets/benchmark_enwik8.svg)

| 评测设置 | 模型 | 参数量 | 步数 | Val Loss | Val BPC |
|---|---|---:|---:|---:|---:|
| 60s（3 种子） | ModernGPT 2026 | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| 60s（3 种子） | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| 90s（3 种子） | ModernGPT 2026 | 10.81M | 608 | 1.4648 ± 0.0313 | 2.113 ± 0.045 |
| 90s（3 种子） | **SlimConvGateGPT** | 10.87M | 356 | **1.4401 ± 0.0023** | **2.078 ± 0.003** |
| 400 步 | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| 400 步 | **DeepConvGateGPT-v1** | 10.88M | 400 | **1.4137** | **2.040** |

负面控制实验：在 GPT-2 BPE 子词分词（`19.6M` 参数）上，卷积变体略逊于 `ModernGPT 2026`（`4.6395` vs `4.6106`），说明该收益特定于无分词器字节级建模。

```bash
python3 reproduce_enwik8.py
```

技术报告：[paper.tex](paper.tex)。许可证：[LICENSE](LICENSE)（MIT）。
