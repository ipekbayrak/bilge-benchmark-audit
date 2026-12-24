# Canlı Hugging Face Gönderi Metinleri

## `BILGEM-AI/ARC-Challenge-TR` — PR #3
https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/discussions/3

`ARC-Challenge-TR.json` içindeki dahili çeviri log sütunları (`__translation_*`) kaldırıldı.

- `__translation_model_keys`, `__translation_model_specs` ve `__translation_quality` alanlarında yer alan iç sunucu adresleri (`kolyoz29`, `kolyoz34`, `kolyoz57`) temizlendi.
- 1.172 satır ve 6 veri sütunu (`id`, `question`, `choices`, `answerKey`, `question translated`, `choices translated`) değiştirilmeden korundu.

Denetim betiği: https://github.com/ipekbayrak/bilge-benchmark-audit

---

## `BILGEM-AI/PIQA-TR` — PR #2
https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/discussions/2

1. `validation[875]` (`label = 1`): İngilizce kaynakta `yarn` / `thread` ayrımı bulunan `sol1_tr` ve `sol2_tr` iki seçenekte de birebir aynı çevrilmişti (`"...ipliği sabitlemek..."`). `data/validation.jsonl` ve `PIQA-TR.json` içinde `sol1_tr` -> `"...yün ipliğini sabitlemek..."` olarak düzeltildi.
2. `README.md`: Mevcut canary GUID korunarak `configs` (`data/train.jsonl`, `data/validation.jsonl`), sütun açıklamaları ve PIQA atfı eklendi.

Denetim betiği: https://github.com/ipekbayrak/bilge-benchmark-audit

---

## `BILGEM-AI/Bilge-9B-base` — PR #9 Yorumu
https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/9

`GSM8K-TR` 5-shot greedy (`do_sample=False`, `temperature=0.0`, BF16, `transformers 5.27.1`, `lm_eval 0.4.13`) ölçümleri:

| Ayar | `strict-match` | `flexible-extract` |
|---|---:|---:|
| Varsayılan (`repetition_penalty=1.1`, `n=20`) | 0,00% (0/20) | 0,00% (0/20) |
| `repetition_penalty=1.0` (`n=20`) | 75,00% (15/20) | 75,00% (15/20) |
| `repetition_penalty=1.0` (tam test, `n=1.319`) | 57,77% (762/1.319) | 58,00% (765/1.319) |

Kayıtlar ve görev dosyaları: https://github.com/ipekbayrak/bilge-benchmark-audit

---

## `BILGEM-AI/Bilge-9B-base` — Discussion #25
https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/25

Tartışma #14 için 4 `BILGEM-AI` Türkçe benchmark'ına (`ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`, `GSM8K-TR`) yönelik `lm-evaluation-harness` görev YAML dosyaları hazırlandı ve `Bilge-9B-base` (`e7579703dd60`, BF16, `transformers 5.27.1`, `lm_eval 0.4.13`) üzerinde çalıştırıldı:

| Görev | Split (`n`) | Protokol | `acc` / `strict` | `acc_norm` / `flexible` |
|---|---:|---|---:|---:|
| `bilge_arc_challenge_tr` | `test` (1.172) | 0-shot Cloze | 44,62% | 46,76% |
| `bilge_arc_challenge_tr_mc` | `test` (1.172) | 0-shot MC (A/B/C/D) | 68,86% | 68,86% |
| `bilge_hellaswag_tr` | `val` (1.554) | 0-shot | 59,33% | 66,15% |
| `bilge_piqa_tr` | `val` (1.838) | 0-shot | 71,71% | 72,36% |
| `bilge_gsm8k_tr` | `test` (1.319) | 5-shot (`repetition_penalty=1.0`) | 57,77% | 58,00% |

YAML görev dosyaları ve ham sonuçlar: https://github.com/ipekbayrak/bilge-benchmark-audit

---

## `BILGEM-AI/Hellaswag-TR` — Discussion #6
https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/discussions/6

`validation` (`1.554` kayıt) üzerinde tespit edilen veri tutarsızlıkları:

- `tr_hellaswag-validation-0508` (`answer = C`): `A` ve `C` şıkları birebir aynı metin.
- `tr_hellaswag-validation-0131` ve `tr_hellaswag-validation-1274`: `B` ve `D` şıkları birebir aynı.
- Aynı `question` ve `answer_text` değerine sahip 11 kopya çift: `0004`/`0441`, `0005`/`0447`, `0009`/`0454`, `0010`/`0455`, `0482`/`0528`, `0489`/`0621`, `0594`/`0738`, `0887`/`1251`, `1162`/`1317`, `0980`/`1421`, `0504`/`1423`.
- Uzunluk dağılımı: Doğru şık `%40,2` oranında en uzun şık (`Bilge-9B-base` BF16 0-shot: `acc = 59,33%`, `acc_norm = 66,15%`).

Denetim betiği: https://github.com/ipekbayrak/bilge-benchmark-audit

---

## `BILGEM-AI/GSM8K-TR` — Discussion #2
https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/discussions/2

`train` split içinde 3 kayıtta `answer translated` sonundaki `####` değeri `gold_answer` ile uyuşmuyor:

- `train[1277]`: `gold_answer = 1035`, `answer translated` sonu `#### 207.00`
- `train[3373]`: `gold_answer = 7200`, `answer translated` sonu `#### 8600`
- `train[4929]`: `gold_answer = 50`, `answer translated` sonu `#### 600`

`test` split (`1.319` kayıt) `####` / `gold_answer` açısından tutarlı; `train`/`test` çakışması `0`.

Denetim betiği: https://github.com/ipekbayrak/bilge-benchmark-audit
