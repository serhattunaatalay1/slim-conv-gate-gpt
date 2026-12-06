# SlimConvGateGPT

[English](README.md) | [Türkçe](README.tr.md) | [Deutsch](README.de.md) | [中文](README.zh.md)

Kausale Faltungserweiterungen für Tokenizer-freie (Byte-Level) Transformer-Sprachmodelle, evaluiert auf `enwik8` (100 MB Wikipedia-Bytes) gegen eine 2026-Transformer-Baseline (`RoPE`, `QK-Norm`, `RMSNorm`, `ReLU^2`, Value-Residual, `Muon`).

![Benchmarks](assets/benchmark_enwik8.svg)

| Regime | Modell | Parameter | Schritte | Val Loss | Val BPC |
|---|---|---:|---:|---:|---:|
| 60s (3 Seeds) | ModernGPT 2026 | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| 60s (3 Seeds) | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| 90s (3 Seeds) | ModernGPT 2026 | 10.81M | 608 | 1.4648 ± 0.0313 | 2.113 ± 0.045 |
| 90s (3 Seeds) | **SlimConvGateGPT** | 10.87M | 356 | **1.4401 ± 0.0023** | **2.078 ± 0.003** |
| 400 Schritte | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| 400 Schritte | **DeepConvGateGPT-v1** | 10.88M | 400 | **1.4137** | **2.040** |

Negativkontrolle: Auf GPT-2-BPE-Subwords (`19.6M`) schnitt die Faltungsvariante schlechter ab (`4.6395` vs `4.6106`).

```bash
python3 reproduce_enwik8.py
```

Technische Notiz: [paper.tex](paper.tex). Lizenz: [LICENSE](LICENSE) (MIT).
