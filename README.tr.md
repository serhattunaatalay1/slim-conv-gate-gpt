# SlimConvGateGPT

[English](README.md) | [Türkçe](README.tr.md) | [Deutsch](README.de.md) | [中文](README.zh.md)

Tokenizer-siz (byte-level) Transformer dil modelleri için hafif nedensel konvolüsyon eklentileri. Modern 2026 Transformer tabanına (`RoPE`, `QK-Norm`, `RMSNorm`, `ReLU^2`, Katman-0 Value-Residual, `Muon`) karşı resmi `enwik8` (100 MB Wikipedia ham byte) üzerinde ölçülmüştür.

## Özet

`SlimConvGateGPT`, taban modele yalnızca `+%0.51` parametre (`10.87M` vs `10.81M`) ekler:
1. QKV projeksiyonlarında çok-ölçekli genişleyen nedensel derinlik konvolüsyonu (`k=4`, `dilation = [1, 2, 4, 1, 2, 1]`).
2. `ReLU^2` MLP gizli katmanının içinde nedensel derinlik konvolüsyonu (`k=3`, katman başına `4.608` parametre).
3. U-Net katmanlar-arası atlama, embedding artık enjeksiyonu, sıfır-başlatmalı çıkış projeksiyonları ve logit soft-capping (`30 * tanh(z / 30)`).

![Mimari](assets/architecture.svg)

## Sonuçlar (`enwik8`, NVIDIA T4 GPU)

![enwik8 Sonuçları](assets/benchmark_enwik8.svg)

| Rejim | Model | Parametre | Adım | Val Loss | Val BPC |
|---|---|---:|---:|---:|---:|
| Eşit süre (60s, 3 seed) | ModernGPT 2026 | 10.81M | 397 | **1.4791 ± 0.0055** | **2.134 ± 0.008** |
| Eşit süre (60s, 3 seed) | SlimConvGateGPT | 10.87M | 227 | 1.5231 ± 0.0030 | 2.197 ± 0.004 |
| Eşit süre (90s, 3 seed) | ModernGPT 2026 | 10.81M | 608 | 1.4648 ± 0.0313 | 2.113 ± 0.045 |
| Eşit süre (90s, 3 seed) | **SlimConvGateGPT** | 10.87M | 356 | **1.4401 ± 0.0023** | **2.078 ± 0.003** |
| Eşit adım (400) | ModernGPT 2026 | 10.81M | 400 | 1.4707 | 2.122 |
| Eşit adım (400) | **DeepConvGateGPT-v1** | 10.88M | 400 | **1.4137** | **2.040** |

Negatif kontrol: GPT-2 BPE tokenlarında (`19.6M` param) konvolüsyonlu yapı `ModernGPT 2026`'nın gerisinde kalmıştır (`4.6395` vs `4.6106`). Kazanç byte-level (tokenizer-siz) modellemeye özgüdür.

## Tekrarlama

```bash
git clone https://github.com/serhattunaatalay1/slim-conv-gate-gpt.git
cd slim-conv-gate-gpt
python3 reproduce_enwik8.py
```

Teknik not (LaTeX): [paper.tex](paper.tex). Lisans: [LICENSE](LICENSE) (MIT).
