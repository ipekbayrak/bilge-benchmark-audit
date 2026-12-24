# TÜBİTAK BİLGEM (`BILGEM-AI`) Türkçe Benchmark Veri Setleri Kalite & Şema Denetim Raporu

> **Kapsam:** Hugging Face `BILGEM-AI` organizasyonu altında yayınlanan 5 resmî Türkçe değerlendirme veri setinin tamamı (14.841 kayıt) otomatik + manuel doğrulama ile incelenmiştir.  
> **Tekrarlanabilirlik:** Tüm bulgular sıfır harici bağımlılıkla [`scripts/audit_benchmarks.py`](../scripts/audit_benchmarks.py) üzerinden birebir yeniden üretilebilir.  
> **Atıf:** *Built with Bilge / Bilge ile geliştirilmiştir.* Bağımsız topluluk katkısıdır; TÜBİTAK BİLGEM ile resmî bir bağı bulunmamaktadır.

---

## Yönetici Özeti

| Veri Seti | Split & Satır | Dosya Boyutu | Temiz Veri Tahmini | Öne Çıkan Doğrulanmış Bulgular |
|---|---:|---:|---:|---|
| `BILGEM-AI/ARC-Challenge-TR` | `test`: 1.172 | 13,76 MB | ~0,89 MB (**%93,5 şişkinlik**) | 17 dahili `__translation_*` meta sütunu ve iç küme URL'leri (`kolyoz*`); boşluklu sütun adları; karışık `A-E`/`1-4` etiketleri |
| `BILGEM-AI/Hellaswag-TR` | `validation`: 1.554 | 3,04 MB | ~2,72 MB (%10,5) | **1 kritik doğru-şık çakışması (`A == C`)**, 2 tekrarlayan çeldirici (`B == D`), **11 tam kopya soru**, ölçülebilir **uzunluk yanlılığı** (%40,2 en uzun = doğru) |
| `BILGEM-AI/PIQA-TR` | `train`: 150 · `val`: 1.838 | 1,20 MB (+1,30 MB kök kopya) | ~1,20 MB | **1 kritik çeviri çakışması (`sol1_tr == sol2_tr`, `label=1`)**, kök dizinde çift `PIQA-TR.json` dosyası, eksik Dataset Card (494 bayt) |
| `BILGEM-AI/GSM8K-TR` | `train`: 7.473 · `test`: 1.319 | 14,88 MB | ~10,47 MB (**%29,6 şişkinlik**) | `test` sayısal bütünlüğü çok yüksek (%100 `####` uyumu); `train` içinde **3 `answer translated` / `gold_answer` çelişkisi**, 8 dahili `__translation_*` sütunu |
| `BILGEM-AI/EA-MT-Benchmark-1375` | `validation`: 1.375 | 0,48 MB | ~0,48 MB (%0) | **Temiz / referans standart** — yapısal hata veya dahili meta veri şişkinliği tespit edilmedi |

---

## 1. `BILGEM-AI/ARC-Challenge-TR` (`test`, 1.172 satır)

### Bulgular
1. **%93,5 Dosya Şişkinliği ve Dahili Altyapı Meta Verisi (Yüksek Öncelik):**
   * `ARC-Challenge-TR.json` dosyası **13,76 MB** (`13.763.576` bayt) boyutundadır; yalnızca temel değerlendirme alanları (`id`, `question`, `choices`, `answerKey`, `question translated`, `choices translated`) tutulduğunda veri boyutu **~0,89 MB**'a düşmektedir (**~15× küçülme**).
   * Her kayıtta 17 adet dahili çeviri hattı hata ayıklama sütunu (`__translation_model_keys`, `__translation_model_specs`, `__translation_quality`, `__translation_attempts`, vb.) yer almaktadır.
   * Bu alanlar içinde dahili sunucu/küme uç noktaları (`http://kolyoz29:8004/v1`, `http://kolyoz34:30000/v1`, `http://kolyoz57:30000/v1`) ve çeviri yargıç ayarları açıkça görünmektedir *(API anahtarı/parola gibi gizli kimlik bilgisi tespit edilmemiştir)*.
2. **Şema & Standart Araç Uyumluluğu:**
   * Sütun adlarında boşluk (`question translated`, `choices translated`) yer alması Jinja/YAML tabanlı değerlendirme çerçevelerinde doğrudan erişimi zorlaştırmaktadır.
   * `answerKey` değerleri hem harf (`A–E`, 1.150 satır) hem rakam (`1–4`, 22 satır) içerir ve şık sayısı 3, 4 veya 5 olabilmektedir (bu durum orijinal AI2 ARC-Challenge kaynağından gelmektedir; ancak değerlendirme betiklerinin etiket eşlemesini dinamik yapması gerekir).
3. **Olumlu Doğrulama:** Tüm 1.172 satırda `__translation_status == "ok"`, geçersiz `answerKey` veya bozuk şık sayısı **0**'dır.

### Öneri
* Tüm `__translation_*` sütunlarının kamu dosyasından kaldırılması (veya ayrı bir iç log reposunda tutulması) ve mümkünse boşluksuz sütun adlarıyla (`question_tr`, `choices_tr`) temiz sürüm yayınlanması.

---

## 2. `BILGEM-AI/Hellaswag-TR` (`validation`, 1.554 satır)

### Bulgular
1. **Kritik Hata — Doğru Cevap ile Çeldirici Birebir Aynı (1 soru):**
   * **ID:** `tr_hellaswag-validation-0508` (indeks `507`), `answer = "C"`
   * **A şıkkı:** `"Bal tüketerek boğazdaki tahrişi azaltmak. Tavuk suyu çorbası içmek boğazı rahatlatır."`
   * **C şıkkı (DOĞRU):** `"Bal tüketerek boğazdaki tahrişi azaltmak. Tavuk suyu çorbası içmek boğazı rahatlatır."`
   * **Etki:** Log-olasılık tabanlı değerlendirmede `A` ve `C` birebir aynı skoru alır; standart `argmax` ilk indeksi (`A`) seçeceği için her model bu sorudan deterministik olarak yanlış alır.
2. **Tekrarlayan Çeldiriciler (2 soru):**
   * `tr_hellaswag-validation-0131` (indeks `130`, `answer = "A"`): `B` ve `D` şıkları birebir aynı.
   * `tr_hellaswag-validation-1274` (indeks `1273`, `answer = "A"`): `B` ve `D` şıkları birebir aynı.
   * **Etki:** Bu 2 soru fiilen 4 şıklı yerine 3 şıklı olarak çalışmaktadır.
3. **11 Tam Kopya Soru + Doğru Cevap Çifti (`validation` içi tekrar):**
   * Aşağıdaki 11 kayıt çifti aynı `question` ve aynı `answer_text` değerine sahiptir:
     * `0004` / `0441` · `0005` / `0447` · `0009` / `0454` · `0010` / `0455` · `0482` / `0528` · `0489` / `0621` · `0594` / `0738` · `0887` / `1251` · `1162` / `1317` · `0980` / `1421` · `0504` / `1423`
   * Ek olarak 4 çiftte aynı soru bağlamı farklı sonlandırmayla yer almaktadır.
4. **Ölçülebilir Uzunluk Yanlılığı (Metodolojik Not):**
   * Doğru sonlandırma 4 şık içinde **%40,2** oranında kesin en uzun, **%27,0** oranında kesin en kısa şıktır *(tekdüze beklenti: her ikisi için %25,0)*.
   * Medyan uzunluk: doğru şık **122,0 karakter** vs. çeldiriciler **115,0 karakter**.
   * Cevap etiketi dağılımı: `C: 422`, `D: 388`, `B: 376`, `A: 368`.
   * **Etki:** Uzunluk normalizasyonu yapılmayan `acc` ile uzunluk normalize `acc_norm` arasında sistematik fark oluşabilir; tüm değerlendirme raporlarında her iki metriğin birlikte sunulması önerilir.

### Öneri
* `tr_hellaswag-validation-0508`, `0131` ve `1274` kayıtlarındaki tekrar şıkların düzeltilmesi, 11 kopya kaydın tekilleştirilmesi ve dataset kartında hem `acc` hem `acc_norm` raporlama notunun eklenmesi.

---

## 3. `BILGEM-AI/PIQA-TR` (`train`: 150 · `validation`: 1.838)

### Bulgular
1. **Kritik Çeviri Çakışması — İki Seçenek Birebir Aynı (1 soru):**
   * **Split & İndeks:** `validation[875]`, `label = 1`
   * **Orijinal İngilizce:**
     * `sol1`: *"Remember to back stitch at the start and end of your sewn lines to secure the **yarn**."*
     * `sol2`: *"Remember to back stitch at the start and end of your sewn lines to secure the **thread**."*
   * **Türkçe Çeviri:** Her iki cümle de harfi harfine aynı çevrilmiştir:
     * `sol1_tr`: `"Diktiğiniz çizgilerin başında ve sonunda ipliği sabitlemek için ters dikiş atmayı unutmayın."`
     * `sol2_tr`: `"Diktiğiniz çizgilerin başında ve sonunda ipliği sabitlemek için ters dikiş atmayı unutmayın."`
   * **Öneri Düzeltme:** `sol1_tr` içinde `"yün ipliği / örgü ipliğini"`, `sol2_tr` içinde `"dikiş ipliğini"` ayrımı yapılmalıdır.
2. **Repo Hijyeni & Eksik Dataset Card:**
   * Kök dizindeki `PIQA-TR.json` (1,30 MB; `train` ve `validation` anahtarlı sözlük) ile `data/train.jsonl` + `data/validation.jsonl` (1,20 MB) aynı veriyi iki kez barındırmaktadır.
   * `README.md` yalnızca 494 bayttır; lisans bilgisi, `configs` tanımı, orijinal PIQA atfı (Bisk et al., 2020) ve sütun şeması eksiktir.

---

## 4. `BILGEM-AI/GSM8K-TR` (`train`: 7.473 · `test`: 1.319)

### Bulgular
1. **`test` Split Yüksek Bütünlük:** Tüm 1.319 test sorusunda `answer translated` sonundaki `####` yanıtı `gold_answer` ile **%100 uyumludur** ve tüm `gold_answer` değerleri temiz tam sayıdır. *(Yalnızca birkaç soruda `.5`, `$.1`, `$.15` gibi İngilizce baştan noktalı ondalık biçimi korunmuştur.)*
2. **`train` Split İçinde 3 Nihai Yanıt Çelişkisi:**
   * `train[1277]`: `gold_answer = "1035"`, `answer translated` sonu `#### 207.00`
   * `train[3373]`: `gold_answer = "7200"`, `answer translated` sonu `#### 8600`
   * `train[4929]`: `gold_answer = "50"`, `answer translated` sonu `#### 600`
   * **Etki:** `train` split'inden rastgele few-shot örnek seçildiğinde bu 3 örnekten biri denk gelirse çelişkili çözüm gösterebilir.
3. **Dosya Şişkinliği:** 8 dahili `__translation_*` sütunu toplam boyutu **%29,6** (~4,4 MB) artırmaktadır. `train` ve `test` arasında soru çakışması **0**'dır.

---

## 5. `BILGEM-AI/EA-MT-Benchmark-1375` (`validation`, 1.375 satır)

* Hiçbir boş alan, bozuk karakter, dahili meta veri veya tekrar kayıt tespit edilmemiştir. README, lisans (`cc-by-sa-4.0`) ve akademik atıflar eksiksizdir — diğer 4 benchmark reposu için referans şablon niteliğindedir.

---

## 6. `BILGEM-AI/Bilge-9B-base` Tam BF16 Değerlendirme & Teknik Tanı Sonuçları

> **Ortam:** Google Colab Pro+ · `NVIDIA L4 (22,03 GB VRAM)` · `dtype=bfloat16` · `torch 2.16.0+cu132` · `transformers 5.27.1` · `lm_eval 0.4.13`  
> **Model Revizyonu:** `BILGEM-AI/Bilge-9B-base` @ `e7579703dd60b6ad3b97630560cc4840f7ba755b`  
> **İzlenebilirlik:** Tüm ham JSON çıktıları, örnek kayıtları ve SHA-256 doğrulama özetleri [`tools/cloud/LEDGER.jsonl`](../tools/cloud/LEDGER.jsonl) içinde kayıtlıdır.

### 6.1. Tam Benchmark Sonuçları (5.883 Test/Validation Sorusu · Tam BF16)

| Benchmark | Split (`n`) | Protokol | `acc` / `strict-match` | `acc_norm` / `flexible` | Resmî Model Kartı | Temiz Alt Küme & Gözlem |
|---|---:|---|---:|---:|---:|---|
| `BILGEM-AI/ARC-Challenge-TR` | `test` (1.172) | 0-shot Cloze (`Soru:/Cevap:`) | 44,62% ±1,45 | **46,76%** ±1,46 | 54,35% | Şablon seçimi sonucu büyük ölçüde değiştiriyor |
| `BILGEM-AI/ARC-Challenge-TR` | `test` (1.172) | 0-shot MC Etiket (`A./B./C./D.`) | **68,86%** ±1,35 | **68,86%** ±1,35 | 54,35% | Cloze'a göre **+22,10 puan** fark |
| `BILGEM-AI/Hellaswag-TR` | `val` (1.554) | 0-shot Continuation | **59,33%** ±1,25 | **66,15%** ±1,20 | 58,40% | Uzunluk yanlılığı **+6,82 puan**; `0508` (`A==C`) → `0.0`; temiz (`n=1.540`): `59,29% / 66,10%` |
| `BILGEM-AI/PIQA-TR` | `val` (1.838) | 0-shot (`Amaç:/Çözüm:`) | **71,71%** ±1,05 | **72,36%** ±1,04 | 72,91% | `val[875]` (`sol1_tr==sol2_tr`) → `0.0`; temiz (`n=1.837`): `71,75% / 72,40%` |
| `BILGEM-AI/GSM8K-TR` | `test` (1.319) | 5-shot CoT (`rp=1.0`, greedy) | **57,77%** ±1,36 (762/1.319) | **58,00%** ±1,36 (765/1.319) | 51,48% | Yalnızca 44 `[invalid]` (30'u 512 token sınırı); resmî skordan **+6,29 puan** yüksek |

### 6.2. Kritik Bulgu: `generation_config.json` içindeki `repetition_penalty: 1.1` Etkisi (HF PR #9 Kanıtı)

`BILGEM-AI/Bilge-9B-base` deposundaki `generation_config.json`, temel model olmasına rağmen `do_sample: true, temperature: 0.6, top_p: 0.9, repetition_penalty: 1.1` varsayılanlarıyla geliyor. `lm-evaluation-harness` greedy (`do_sample=False, temperature=0.0`) çalıştırsa bile `repetition_penalty: 1.1` değerini devralıyor ve matematik çözümlerinde aynı sayı/değişkenlerin tekrarını cezalandırarak çıktıyı tamamen bozuyor.

Aynı 20 `GSM8K-TR` sorusu, aynı 5-shot prompt ve aynı greedy ayarlarla yapılan kontrollü A/B deneyi:

| Koşul | `strict-match` | `flexible-extract` | Süre (L4 BF16) |
|---|---:|---:|---:|
| Varsayılan `generation_config.json` (`repetition_penalty=1.1`) | **0,00%** (0/20) | **0,00%** (0/20) | 173,8 sn |
| Yalnızca `--gen_kwargs repetition_penalty=1.0` | **75,00%** (15/20) | **75,00%** (15/20) | 112,7 sn |

### 6.3. Tokenizer & Özel Token Tanısı
* **Sözlük & Verimlilik:** `vocab_size = 144.000` (`TokenizersBackend`). 5 Türkçe test cümlesinde `%100` kayıpsız round-trip; hukuk/teknik/genel Türkçe cümlelerde **1,09–1,22 token/kelime** (`6,07–7,50 karakter/token`) verimlilik.
* **Çift BOS Riski Doğrulandı (`double_bos_risk: true`):** `tokenizer(text, add_special_tokens=True)` metnin başına otomatik `<|im_start|>` (`id=0`) ekliyor; metin zaten `<|im_start|>` ile başlıyorsa `[0, 0, ...]` şeklinde çift BOS üretiyor (post-training/SFT yapanların `add_special_tokens=False` kullanması gerekir).

