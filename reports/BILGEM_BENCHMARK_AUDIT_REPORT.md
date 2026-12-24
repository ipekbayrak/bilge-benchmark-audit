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
