# `BILGEM-AI` Türkçe Benchmark Denetimi ve `Bilge-9B-base` BF16 Ölçümleri

> *Built with Bilge / Bilge ile geliştirilmiştir.* Bağımsız çalışma; TÜBİTAK BİLGEM ile resmî bağı yoktur.  
> Tekrarlanabilir denetim betiği: [`scripts/audit_benchmarks.py`](../scripts/audit_benchmarks.py) · Ham ölçüm günlüğü: [`tools/cloud/LEDGER.jsonl`](../tools/cloud/LEDGER.jsonl)

---

## 1. Veri Seti Denetim Bulguları

* **`BILGEM-AI/ARC-Challenge-TR` (`test`, 1.172):** `__translation_*` dahili çeviri log sütunlarında iç sunucu uç noktaları (`kolyoz29`, `kolyoz34`, `kolyoz57`) yer alıyordu (API anahtarı veya parola yok). 1.172 satırın tamamında `__translation_status == "ok"` ve şık/etiket yapısı tutarlı. Dahili sütunların kaldırıldığı dosya PR #3 ile iletildi.
* **`BILGEM-AI/PIQA-TR` (`train`: 150, `validation`: 1.838):** `validation[875]` (`label = 1`) kaydında İngilizce `yarn` / `thread` ayrımı kaybolarak `sol1_tr` ve `sol2_tr` birebir aynı çevrilmişti. Düzeltme ve `README.md` `configs`/atıf eklemesi PR #2 ile iletildi.
* **`BILGEM-AI/Hellaswag-TR` (`validation`, 1.554):**
  * `tr_hellaswag-validation-0508` (`answer = C`): `A` ve `C` şıkları birebir aynı.
  * `tr_hellaswag-validation-0131` ve `1274`: `B` ve `D` şıkları birebir aynı.
  * Aynı `question` ve `answer_text` değerine sahip 11 kopya çift: `0004`/`0441`, `0005`/`0447`, `0009`/`0454`, `0010`/`0455`, `0482`/`0528`, `0489`/`0621`, `0594`/`0738`, `0887`/`1251`, `1162`/`1317`, `0980`/`1421`, `0504`/`1423`.
  * Doğru şık `%40,2` oranında en uzun şık (medyan 122 vs. 115 karakter).
* **`BILGEM-AI/GSM8K-TR` (`train`: 7.473, `test`: 1.319):** `test` split `%100` tutarlı, `train`/`test` çakışması `0`. `train` içinde 3 kayıtta `answer translated` sonundaki `####` değeri `gold_answer` ile uyuşmuyor: `train[1277]` (`207.00` vs. `1035`), `train[3373]` (`8600` vs. `7200`), `train[4929]` (`600` vs. `50`).
* **`BILGEM-AI/EA-MT-Benchmark-1375` (`validation`, 1.375):** Yapısal hata veya tekrar tespit edilmedi.

---

## 2. `BILGEM-AI/Bilge-9B-base` BF16 Ölçümleri

Ortam: `NVIDIA L4 (22 GB VRAM, BF16)` · `transformers 5.27.1` · `lm_eval 0.4.13` · revizyon `e7579703dd60`.

| Görev | Split (`n`) | Protokol | `acc` / `strict` | `acc_norm` / `flexible` | Model Kartı |
|---|---:|---|---:|---:|---:|
| `bilge_arc_challenge_tr` | `test` (1.172) | 0-shot Cloze | 44,62% | 46,76% | 54,35% |
| `bilge_arc_challenge_tr_mc` | `test` (1.172) | 0-shot MC (A/B/C/D) | 68,86% | 68,86% | 54,35% |
| `bilge_hellaswag_tr` | `val` (1.554) | 0-shot | 59,33% | 66,15% | 58,40% |
| `bilge_piqa_tr` | `val` (1.838) | 0-shot | 71,71% | 72,36% | 72,91% |
| `bilge_gsm8k_tr` | `test` (1.319) | 5-shot (`repetition_penalty=1.0`) | 57,77% | 58,00% | 51,48% |

### `repetition_penalty` Karşılaştırması (`GSM8K-TR`, 5-shot greedy, `n=20`)

| Ayar | `strict-match` | `flexible-extract` |
|---|---:|---:|
| Varsayılan `generation_config.json` (`repetition_penalty=1.1`) | 0,00% (0/20) | 0,00% (0/20) |
| `repetition_penalty=1.0` | 75,00% (15/20) | 75,00% (15/20) |

### 3 Model Kontrollü BF16 Karşılaştırması (Aynı `lm-eval` Görevleri · L4 BF16 · 0-shot)

| Görev (`n`) | `Bilge-9B-base` | `glm-4-9b-hf` | `Qwen3-8B-Base` |
|---|---:|---:|---:|
| `bilge_arc_challenge_tr` (Cloze, `acc` / `acc_norm`, 1.172) | 44,62% / 46,76% | 41,13% / 44,45% | 42,58% / 44,20% |
| `bilge_arc_challenge_tr_mc` (A/B/C/D, `acc`, 1.172) | 68,86% | 79,52% | 83,53% |
| `bilge_hellaswag_tr` (`acc` / `acc_norm`, 1.554) | 59,33% / 66,15% | 57,59% / 63,96% | 51,22% / 59,20% |
| `bilge_piqa_tr` (`acc` / `acc_norm`, 1.838) | 71,71% / 72,36% | 66,05% / 66,05% | 62,89% / 62,84% |

---

## 3. 4,1 Milyonluk Açık Eğitim Veri Setleri Sızıntı (Contamination) Taraması

5 `BILGEM-AI` eğitim veri setinin tamamı (`4.105.891` kayıt) 5 resmî değerlendirme split'ine (`GSM8K-TR test`, `ARC-Challenge-TR test`, `Hellaswag-TR val`, `PIQA-TR val`, `EA-MT-1375 val`) karşı 10-kelimelik n-gram + birebir alt dize taramasından geçirildi ([`scripts/colab_audit_corpora.py`](../scripts/colab_audit_corpora.py)):

| Eğitim Veri Seti | Kayıt | Tam Kopya | `<think>` Artığı | Birebir Benchmark Sızıntısı |
|---|---:|---:|---:|---|
| `BILGEM-AI/BILGE-Synthetic-Math` | 1.299.927 | 0 | 0 | 0 |
| `BILGEM-AI/BILGE-Synthetic-Stories` | 1.293.368 | 0 | 0 | 0 |
| `BILGEM-AI/BILGE-Synthetic-Web` | 893.729 | 0 | 0 | 0 |
| `BILGEM-AI/Bilge-Tiny-MathQs` | 310 | 0 | 0 | 0 |
| `BILGEM-AI/BILGE-Wiki-Tr-Plus` | 618.557 | 4.001 (`%0,65`) | 0 | `Hellaswag-TR` val: **20** benzersiz doğru cevap birebir alt dize (diğer 4 benchmark: `0`) |

---

## 4. 5.883 Türkçe Benchmark Sorusunda Tokenizer Karşılaştırması

Tüm 4 Türkçe benchmark metni (`188.286` kelime, `1.355.967` karakter) üzerinde ([`reports/tokenizer_5883_comparison.json`](tokenizer_5883_comparison.json)):

| Model Tokenizer | Toplam Token | Token / Kelime | Karakter / Token | `Bilge-9B-base` Oranı |
|---|---:|---:|---:|---:|
| `BILGEM-AI/Bilge-9B-base` | 286.222 | 1,52 | 4,74 | 1,00× |
| `zai-org/glm-4-9b-hf` | 476.298 | 2,53 | 2,85 | 1,66× |
| `Qwen/Qwen3-8B-Base` | 480.140 | 2,55 | 2,82 | 1,68× |

---

## 5. `Bilge-9B-base` 2K–38K Türkçe Uzun Bağlam (*Needle-in-a-Haystack*) Ölçümü

Ortam: `NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM, BF16, SDPA)` · `do_sample=False`, `repetition_penalty=1.0`.  
Samanlık: `BILGEM-AI/BILGE-Wiki-Tr-Plus` Türkçe maddeleri (`seed=42`); 3 bağımsız kurgusal Türkçe olgu × 5 derinlik (`%10–%90`) + `0K` kontrol (`3/3`, `%100`). Betik: [`scripts/colab_long_context_niah.py`](../scripts/colab_long_context_niah.py).

| Bağlam (Token) | Doğruluk | Derinlikler (`%10 / %30 / %50 / %70 / %90`) | Ort. Süre (sn) | Tepe VRAM (GB) |
|---:|---:|---|---:|---:|
| 2.048 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0,28 | 17,34 |
| 4.096 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0,52 | 17,87 |
| 8.192 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0,74 | 18,89 |
| 16.384 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 1,65 | 20,91 |
| 24.576 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 2,47 | 22,94 |
| 32.768 | 100,0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 3,37 | 24,98 |
| 38.912 | 86,7% (13/15) | 1/3 · 3/3 · 3/3 · 3/3 · 3/3 | 4,15 | 26,47 |

Yalnızca `38.912` token uzunluğunda ve `%10` derinlikte (sorgudan ~35K token önce) 2 hata oluştu (`839241 -> 8391`, `Serdar Karaca -> Turan ERGÜN`); `32.768` tokena kadar tüm derinliklerde `%100` (`90/90`) hatırlama ölçüldü.

