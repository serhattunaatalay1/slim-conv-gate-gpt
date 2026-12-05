<div align="center">

# ⚡ SlimConvGateGPT

### Tokenizer-siz (Byte-Level) Dil Modelleri İçin Çok-Ölçekli QKV & MLP-İçi Nedensel Konvolüsyon Mimarisi

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Benchmark: enwik8](https://img.shields.io/badge/Benchmark-enwik8%20(100MB)-0ea5e9.svg)](#resmi-enwik8-sonuçları)
[![Makale: LaTeX](https://img.shields.io/badge/Makale-LaTeX-6366f1.svg)](paper.tex)

[English](README.md) · **Türkçe** · [Deutsch](README.de.md) · [中文](README.zh.md)

</div>

---

**SlimConvGateGPT**, modern 2026 Transformer tabanına (`RoPE + QK-Norm + RMSNorm + ReLU² + Value-Residual + Muon`) sadece **+%0.51 ekstra parametre** (+55K / 10.8M model) ekleyerek resmi **100 MB Wikipedia (`enwik8`)** benchmark'ında:
- Eşit adımda (400 adım): **`-0.082 BPC`** (`2.122 → 2.040 BPC`)
- Eşit sürede (90 saniye T4 GPU): **`-0.040 BPC`** (`2.124 → 2.084 BPC`) — üstelik **%43 daha az eğitim adımıyla** (`337` vs `592`)

daha iyi performans elde eder.

<p align="center">
  <img src="assets/benchmark_enwik8.svg" alt="SlimConvGateGPT enwik8 ve TinyShakespeare Sonuçları" width="100%"/>
</p>

## Mimari Tasarım

Tokenizer-siz (doğrudan ham UTF-8 byte'ları okuyan) Transformer'lar, ilk katmanlarının önemli kısmını yerel harf/ek gruplamalarını öğrenmeye harcar. **SlimConvGateGPT**, küresel öz-dikkati korurken iki stratejik noktaya birim-başlatmalı (identity-init) yerel nedensel konvolüsyon ekler:

1. **Çok-Ölçekli Genişleyen Nedensel QKV Konvolüsyonu (`k=4`, `dilation = [1, 2, 4, 1, 2, 1]`)**.
2. **MLP-İçi Nedensel Konvolüsyon (`k=3`):** `ReLU²` MLP gizli katmanının (`4d` kanal) tam *içine* yerleştirilir (katman başına yalnızca `4.608` parametre).
3. **U-Net Katmanlar-Arası Atlama**, embedding artık enjeksiyonu, sıfır-başlatmalı çıkış projeksiyonları ve logit soft-capping (`30 · tanh(z / 30)`).

<p align="center">
  <img src="assets/architecture.svg" alt="SlimConvGateGPT Blok Mimarisi" width="100%"/>
</p>

---

## Resmi `enwik8` Sonuçları (NVIDIA T4 GPU, 90M Eğitim / 5M Doğrulama Byte'ı)

| Rejim | Model | Parametre | Adım | Val Loss (↓) | Val BPC (↓) |
|---|---|---:|---:|---:|---:|
| Eşit Süre (60s, 3-seed) | **ModernGPT 2026** | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| Eşit Süre (60s, 3-seed) | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| **Eşit Süre (90s)** | ModernGPT 2026 | 10.81M | 592 | 1.4726 | 2.124 |
| **Eşit Süre (90s)** | **SlimConvGateGPT** | **10.87M** | **337** | **1.4446** | **2.084** |
| **Eşit Adım (400)** | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| **Eşit Adım (400)** | **DeepConvGateGPT-v1** | **10.88M** | **400** | **1.4137** | **2.040** |

### Dürüst Sınır Analizi (BPE Negatif Kontrolü)
- **Kesişim noktası (~75s):** İlk 60 saniyede `ModernGPT 2026` daha hızlı adım attığı için öndedir. 90 saniyede `ModernGPT` `1.47` tavanına çarparken **`SlimConvGateGPT` `1.4446` (`2.084 BPC`)** ile öne geçer.
- **Kelime (BPE) Negatif Kontrolü:** GPT-2 BPE tokenlarında (19.6M param) konvolüsyonlu yapı `ModernGPT 2026`'nın gerisinde kalmıştır (`4.6395` vs `4.6106`). Bu mimari özellikle **tokenizer-siz byte-level modeller** (ve Türkçe gibi sondan eklemeli diller) için etkilidir.

---

## 3 Dakikada Tekrarla (Ücretsiz Google Colab T4 GPU)

```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```

Teknik makale (LaTeX): [`paper.tex`](paper.tex)
