# `BILGEM-AI` Türkçe Benchmark Veri Setleri Kalite Denetimi ve `Bilge-9B-base` BF16 Değerlendirme Raporu

> **Kapsam:** Hugging Face `BILGEM-AI` organizasyonundaki 5 Türkçe benchmark veri setinin tamamı (14.841 kayıt) denetlendi ve `BILGEM-AI/Bilge-9B-base` modeli 4 değerlendirme görevinde (5.883 test/validation sorusu) BF16 hassasiyetinde ölçüldü.  
> **Tekrarlanabilirlik:** Veri denetimi [`scripts/audit_benchmarks.py`](../scripts/audit_benchmarks.py) ile harici bağımlılık olmadan yeniden üretilebilir.  
> **Atıf:** *Built with Bilge / Bilge ile geliştirilmiştir.* Bağımsız topluluk çalışmasıdır; TÜBİTAK BİLGEM ile resmî bir bağı yoktur.

---

## 1. Veri Denetimi Özeti

| Veri Seti | Split ve Satır | Mevcut Boyut | Temiz Boyut | Tespit Edilen Bulgular |
|---|---:|---:|---:|---|
| `BILGEM-AI/ARC-Challenge-TR` | `test`: 1.172 | 13,76 MB | 1,16 MB (`%91,6` küçülme, `indent=2`) | 17 dahili `__translation_*` sütunu ve iç sunucu uç noktaları (`kolyoz29`, `kolyoz34`, `kolyoz57`); boşluklu sütun adları; karışık `A-E`/`1-4` etiketleri |
| `BILGEM-AI/Hellaswag-TR` | `validation`: 1.554 | 3,04 MB | ~2,72 MB | 1 doğru-şık/çeldirici çakışması (`A == C`), 2 tekrarlayan çeldirici (`B == D`), 11 tam kopya kayıt çifti, uzunluk yanlılığı (doğru şık `%40,2` en uzun) |
| `BILGEM-AI/PIQA-TR` | `train`: 150 · `val`: 1.838 | 1,20 MB (+1,30 MB kök kopya) | ~1,20 MB | 1 çeviri çakışması (`validation[875]`, `sol1_tr == sol2_tr`, `label=1`), kök dizinde çift `PIQA-TR.json`, eksik `README.md` (494 bayt) |
| `BILGEM-AI/GSM8K-TR` | `train`: 7.473 · `test`: 1.319 | 14,88 MB | ~10,47 MB (`%29,6` küçülme) | `test` içinde `%100` `####` / `gold_answer` uyumu; `train` içinde 3 `answer translated` / `gold_answer` çelişkisi, 8 dahili `__translation_*` sütunu |
| `BILGEM-AI/EA-MT-Benchmark-1375` | `validation`: 1.375 | 0,48 MB | 0,48 MB | Yapısal hata, dahili meta veri veya tekrar kayıt tespit edilmedi |

---

## 2. Veri Seti Bazlı Bulgular

### 2.1. `BILGEM-AI/ARC-Challenge-TR` (`test`, 1.172 satır)
* `ARC-Challenge-TR.json` dosyası `13.763.576` bayt (13,76 MB) boyutundadır. 17 dahili `__translation_*` sütunu kaldırılıp mevcut `indent=2` biçimi korunduğunda dosya `1.160.629` bayta (1,16 MB, `%91,6` küçülme) düşmektedir.
* `__translation_model_keys`, `__translation_model_specs` ve `__translation_quality` alanlarında dahili sunucu uç noktaları (`http://kolyoz29:8004/v1`, `http://kolyoz34:30000/v1`, `http://kolyoz57:30000/v1`) yer almaktadır *(API anahtarı veya parola tespit edilmedi)*.
* 1.172 satırın tamamında `__translation_status == "ok"` olduğu, geçersiz `answerKey` veya eksik şık bulunmadığı doğrulandı. 22 soruda sayısal etiket (`1–4`), 4 soruda 3 şık ve 3 soruda 5 şık yer almaktadır (orijinal AI2 ARC-Challenge kaynağından).
* **İşlem:** 17 dahili sütunu temizleyen dosya değişikliği `BILGEM-AI/ARC-Challenge-TR` PR #3 ile iletildi.

### 2.2. `BILGEM-AI/Hellaswag-TR` (`validation`, 1.554 satır)
* **Doğru şık ile çeldirici aynı (1 kayıt):** `tr_hellaswag-validation-0508` (indeks `507`, `answer = C`) kaydında `A` ve `C` şıkları birebir aynıdır (`"Bal tüketerek boğazdaki tahrişi azaltmak. Tavuk suyu çorbası içmek boğazı rahatlatır."`). Standart `argmax` ilk şıkkı (`A`) seçtiğinden `Bilge-9B-base` BF16 koşusunda `acc = 0.0`, `acc_norm = 0.0` olarak ölçüldü.
* **Tekrarlayan çeldirici (2 kayıt):** `tr_hellaswag-validation-0131` (indeks `130`, `answer = A`) ve `tr_hellaswag-validation-1274` (indeks `1273`, `answer = A`) kayıtlarında `B` ve `D` şıkları birebir aynıdır.
* **Tam kopya kayıt çiftleri (11 çift):** Aynı `question` ve `answer_text` değerine sahip çiftler: `0004`/`0441`, `0005`/`0447`, `0009`/`0454`, `0010`/`0455`, `0482`/`0528`, `0489`/`0621`, `0594`/`0738`, `0887`/`1251`, `1162`/`1317`, `0980`/`1421`, `0504`/`1423`.
* **Uzunluk yanlılığı:** Doğru şık 4 seçenek arasında `%40,2` oranında en uzun, `%27,0` oranında en kısa şık olarak dağılmaktadır (beklenen tekdüze oran: `%25,0`; medyan 122 karakter vs. çeldiriciler 115 karakter). Etiket dağılımı: `C: 422`, `D: 388`, `B: 376`, `A: 368`.
* **İşlem:** Bulgular `BILGEM-AI/Hellaswag-TR` Discussion #6 ile bildirildi.

### 2.3. `BILGEM-AI/PIQA-TR` (`train`: 150 · `validation`: 1.838)
* **Çeviri çakışması (1 kayıt):** `validation[875]` (`label = 1`) kaydında İngilizce `sol1` (*"...to secure the yarn"*) ve `sol2` (*"...to secure the thread"*) iki seçenekte de Türkçeye birebir aynı (*"...ipliği sabitlemek..."*) çevrilmiştir. `Bilge-9B-base` BF16 koşusunda bu kayıt `acc = 0.0`, `acc_norm = 0.0` olarak ölçüldü.
* **Repo yapısı ve `README.md`:** Kök dizinde `PIQA-TR.json` (1,30 MB) ile `data/train.jsonl` + `data/validation.jsonl` (1,20 MB) aynı veriyi çift barındırmaktadır; `README.md` 494 bayttır ve `configs`, sütun şeması ve PIQA atfı eksiktir.
* **İşlem:** `validation[875]` düzeltmesi ve `README.md` güncellemesi `BILGEM-AI/PIQA-TR` PR #2 ile iletildi.

### 2.4. `BILGEM-AI/GSM8K-TR` (`train`: 7.473 · `test`: 1.319)
* `test` split içindeki 1.319 kaydın tamamında `answer translated` sonundaki `####` yanıtı `gold_answer` ile uyumludur; `train` ve `test` arasında soru çakışması `0`'dır.
* `train` split içinde 3 kayıtta `answer translated` sonu ile `gold_answer` çelişmektedir: `train[1277]` (`1035` vs. `207.00`), `train[3373]` (`7200` vs. `8600`), `train[4929]` (`50` vs. `600`).
* 8 dahili `__translation_*` sütunu toplam boyutu `%29,6` (~4,4 MB) artırmaktadır.
* **İşlem:** Bulgular `BILGEM-AI/GSM8K-TR` Discussion #2 ile bildirildi.

### 2.5. `BILGEM-AI/EA-MT-Benchmark-1375` (`validation`, 1.375 satır)
* Boş alan, bozuk karakter, dahili meta veri veya tekrar kayıt tespit edilmedi. `README.md`, lisans (`cc-by-sa-4.0`) ve akademik atıflar eksiksizdir.

---

## 3. `BILGEM-AI/Bilge-9B-base` BF16 Değerlendirme ve Tanı Sonuçları

> **Ortam:** Google Colab Pro+ · `NVIDIA L4 (22,03 GB VRAM)` · `dtype=bfloat16` · `torch 2.16.0+cu132` · `transformers 5.27.1` · `lm_eval 0.4.13`  
> **Model Revizyonu:** `BILGEM-AI/Bilge-9B-base` @ `e7579703dd60b6ad3b97630560cc4840f7ba755b`  
> **İzlenebilirlik:** Tüm ham JSON çıktıları ve SHA-256 özetleri [`tools/cloud/LEDGER.jsonl`](../tools/cloud/LEDGER.jsonl) dosyasında kayıtlıdır.

### 3.1. Tam Benchmark Tablosu (5.883 Soru · BF16)

| Benchmark | Split (`n`) | Protokol | `acc` / `strict` | `acc_norm` / `flexible` | Model Kartı | Temiz Alt Küme ve Not |
|---|---:|---|---:|---:|---:|---|
| `BILGEM-AI/ARC-Challenge-TR` | `test` (1.172) | 0-shot Cloze (`Soru:/Cevap:`) | 44,62% ±1,45 | 46,76% ±1,46 | 54,35% | Şablon formatı skoru belirgin etkiliyor |
| `BILGEM-AI/ARC-Challenge-TR` | `test` (1.172) | 0-shot MC Etiket (`A./B./C./D.`) | 68,86% ±1,35 | 68,86% ±1,35 | 54,35% | Cloze formatına göre +22,10 puan fark |
| `BILGEM-AI/Hellaswag-TR` | `val` (1.554) | 0-shot Continuation | 59,33% ±1,25 | 66,15% ±1,20 | 58,40% | Uzunluk farkı +6,82 puan; `0508` -> `0.0`; temiz (`n=1.540`): `59,29% / 66,10%` |
| `BILGEM-AI/PIQA-TR` | `val` (1.838) | 0-shot (`Amaç:/Çözüm:`) | 71,71% ±1,05 | 72,36% ±1,04 | 72,91% | `val[875]` -> `0.0`; temiz (`n=1.837`): `71,75% / 72,40%` |
| `BILGEM-AI/GSM8K-TR` | `test` (1.319) | 5-shot CoT (`rp=1.0`, greedy) | 57,77% ±1,36 (762/1.319) | 58,00% ±1,36 (765/1.319) | 51,48% | 44 `[invalid]` (30'u 512 token sınırı); model kartından +6,29 puan yüksek |

### 3.2. `generation_config.json` (`repetition_penalty: 1.1`) Etkisi

`BILGEM-AI/Bilge-9B-base` içindeki `generation_config.json`, `do_sample: true, temperature: 0.6, top_p: 0.9, repetition_penalty: 1.1` varsayılanlarıyla gelmektedir. `lm-evaluation-harness` greedy (`do_sample=False, temperature=0.0`) çalıştırılsa dahi `repetition_penalty: 1.1` devralındığı için matematik çözümlerinde sayı ve değişken tekrarı cezalandırılmakta ve çıktılar bozulmaktadır.

Aynı 20 `GSM8K-TR` sorusu üzerinde 5-shot greedy karşılaştırması:

| Koşul | `strict-match` | `flexible-extract` | Süre (L4 BF16) |
|---|---:|---:|---:|
| Varsayılan `generation_config.json` (`repetition_penalty=1.1`) | 0,00% (0/20) | 0,00% (0/20) | 173,8 sn |
| `--gen_kwargs repetition_penalty=1.0` | 75,00% (15/20) | 75,00% (15/20) | 112,7 sn |

### 3.3. Tokenizer ve Özel Token Tanısı
* `vocab_size = 144.000` (`TokenizersBackend`). 5 Türkçe test cümlesinde `%100` kayıpsız round-trip; hukuk/teknik/genel Türkçe metinlerde `1,09–1,22 token/kelime` (`6,07–7,50 karakter/token`) ölçüldü.
* `double_bos_risk: true`: `tokenizer(text, add_special_tokens=True)` metnin başına otomatik `<|im_start|>` (`id=0`) eklemektedir; metin zaten `<|im_start|>` ile başlıyorsa `[0, 0, ...]` şeklinde çift BOS üretilmektedir.
