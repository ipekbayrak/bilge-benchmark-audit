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

---

## 6. `Bilge-9B-base` Nicemleme Doğruluk Ölçümü (5.883 Soru · L4)

Ortam: `NVIDIA L4 (22 GB VRAM)` · `transformers 5.27.1` · `lm_eval 0.4.13` · `GSM8K-TR` 5-shot `repetition_penalty=1.0` ([`reports/bilge9b_quant_complete.json`](bilge9b_quant_complete.json)):

| Sürüm | Yüklü VRAM | ARC-TR Cloze (`acc / norm`) | ARC-TR MC | Hellaswag-TR (`acc / norm`) | PIQA-TR (`acc / norm`) | GSM8K-TR (`strict / flex`) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (taban) | ~18,1 GB | 44,62% / 46,76% | 68,86% | 59,33% / 66,15% | 71,71% / 72,36% | 57,77% / 58,00% |
| 8-bit (`LLM.int8`) | 9,52 GB | 44,03% / 46,08% | 67,83% | 59,07% / 66,47% | 71,38% / 72,52% | 57,09% / 57,24% |
| GPTQ w4/w8 (`KanKilic`) | 6,72 GB | 43,34% / 47,27% | 67,32% | 59,01% / 66,86% | 71,38% / 73,39% | 55,27% / 55,19% |
| 4-bit (`NF4` double-quant) | 5,97 GB | 43,69% / 45,31% | 70,05% | 57,85% / 65,70% | 71,27% / 72,25% | 54,74% / 54,81% |

---

## 7. `AYueksel/TurkishMMLU` (900 Özgün Türkçe Müfredat Sorusu · BF16)

9 ders × 100 test sorusu, resmî `dev` spliti ile 0-shot ve 5-shot (`A–E` log-olasılık, [`reports/turkishmmlu_bf16_3models.json`](turkishmmlu_bf16_3models.json)):

| Ders (`n=100`) | `Bilge-9B-base` (`0s / 5s`) | `glm-4-9b-hf` (`0s / 5s`) | `Qwen3-8B-Base` (`0s / 5s`) |
|---|---:|---:|---:|
| Biyoloji | 33,0% / 47,0% | 49,0% / 52,0% | 61,0% / 68,0% |
| Kimya | 28,0% / 29,0% | 49,0% / 47,0% | 52,0% / 58,0% |
| Coğrafya | 42,0% / 49,0% | 57,0% / 69,0% | 75,0% / 73,0% |
| Tarih | 43,0% / 49,0% | 66,0% / 63,0% | 68,0% / 72,0% |
| Matematik | 33,0% / 31,0% | 32,0% / 38,0% | 26,0% / 46,0% |
| Felsefe | 58,0% / 65,0% | 75,0% / 78,0% | 86,0% / 87,0% |
| Fizik | 33,0% / 43,0% | 42,0% / 52,0% | 53,0% / 64,0% |
| Din Kültürü ve Ahlak Bilgisi | 47,0% / 64,0% | 76,0% / 76,0% | 74,0% / 77,0% |
| Türk Dili ve Edebiyatı | 42,0% / 41,0% | 44,0% / 43,0% | 44,0% / 49,0% |
| **Genel (`n=900`)** | **39,89% / 46,44%** | **54,44% / 57,56%** | **59,89% / 66,00%** |

---

## 8. `BILGEM-AI/Bilge-embedding-1B` Resmî MTEB Türkçe Değerlendirmesi (23 Görev)

Model kaydı: `embeddings-benchmark/mteb#6550` · Sonuç PR'ı: `embeddings-benchmark/results#965` ([`reports/mteb_bilge_embedding_1b_23tasks.json`](mteb_bilge_embedding_1b_23tasks.json)).

* **`MTEB(Multilingual, v2.2)` Türkçe / TR↔EN (10 görev):** Görev ortalaması `82,53%` | Tür ortalaması `78,32%`
* **Tüm 23 Türkçe MTEB görevi:** Görev ortalaması `73,11%` | Tür ortalaması `73,59%` (`BitextMining` `93,54%`, `PairClassification` `83,19%`, `STS` `74,81%`, `Classification` `68,41%`, `Retrieval` `66,96%`, `Clustering` `54,66%`).

---

## 9. `BILGEM-AI/Bilge-gemma3-27b-translate` — `EA-MT-Benchmark-1375` Nicemleme Ölçümü

Ortam: `NVIDIA A100-SXM4-40GB` · `do_sample=False`, `batch_size=32`, resmî model kartı istemi ([`reports/eamt_27b_summary.json`](eamt_27b_summary.json)):

| Sürüm | Yüklü / Pik VRAM | Hız | M-ETA (`1.375` cümle) | chrF++ | BLEU |
|---|---:|---:|---:|---:|---:|
| BF16 *(model kartı)* | ~54 GB / — | — | 43,93% (604) | — | — |
| 8-bit (`LLM.int8`) | 26,89 / 29,02 GB | 2,85 cümle/sn | 43,35% (596) | 69,85 | 47,27 |
| 4-bit (`NF4` double-quant) | 15,16 / 16,81 GB | 6,97 cümle/sn | 43,13% (593) | 68,73 | 44,78 |

---

## 10. `BILGEM-AI/TURPAT-Logo-3K` Veri Bütünlüğü Denetimi

`train` splitindeki 3.074 üçlünün tamamı (9.222 RGB görsel, 8.475 tekil piksel özeti) tarandı ([`reports/turpat_logo_3k_audit.json`](turpat_logo_3k_audit.json)): bozuk görsel `0`, `anchor_img == negative_img` `2` satır (`train[3063]`, `train[3065]`), birebir tekrar üçlü `3` çift (`(449,450)`, `(356,897)`, `(2798,2800)`), `anchor_img == positive_img` `37` satır. Bütünlük denetimi ve isteğe bağlı `--exclude-degenerate` filtresi `tubitak-bilgem-yte/TURPAT-Logo-3K-Eval#1` ile eklendi.

---

## 11. `Bilge-9B-base` Bilgi ve Çoktan Seçmeli Format Ayrıştırması (`TurkishMMLU`, A100)

`AYueksel/TurkishMMLU` üzerindeki ~20 puanlık farkın kaynaklarını ayrıştırmak için 3 kontrollü ölçüm yapıldı ([`scripts/colab_bilge9b_knowledge_vs_format.py`](../scripts/colab_bilge9b_knowledge_vs_format.py), [`reports/bilge9b_knowledge_vs_format.json`](bilge9b_knowledge_vs_format.json)):

1. **Cloze puanlama (A–E harfleri olmadan tam şık metni, BF16):** `Bilge-9B-base` `22,89%` ham / `26,33%` token-norm; `glm-4-9b-hf` `26,67%` / `28,89%`; `Qwen3-8B-Base` `32,89%` / `34,67%`.
2. **5 yönlü döngüsel şık permütasyonu (4.500 geçiş, BF16):** `Bilge-9B-base` tahmin dağılımı `A: %29,6`, `B: %21,9`, `C: %28,1`, `D: %11,5`, `E: %8,8`; 5 kaydırmada aynı içeriği seçme oranı `%14,78` (`Qwen3-8B-Base`: `%46,78`). Yalnızca döngüsel olasılık ortalaması `Bilge-9B-base` skorunu `%40,89 -> %44,78` (`+3,89` puan) yükseltti (`Qwen3-8B-Base`: `%60,22 -> %64,67`).
3. **Sıfır konu çakışmalı format-odaklı QLoRA (`malhajar/mmlu_tr-v0.2` içindeki 21 ayrık üniversite/meslek konusundan 1.200 örnek, yalnızca cevap harfi kaybı, NF4):**
   * `TurkishMMLU 0-shot`: `%39,89 -> %48,78` (`+8,89` puan; `5-shot`: `%47,22`) — en yüksek artışlar Din Kültürü (`+26`), Coğrafya (`+18`), Biyoloji (`+10`), Kimya (`+9`).
   * `ARC-TR MC`: `%68,86 -> %76,02` (`+7,16` puan) · `ARC-TR Cloze`: `%44,62/%46,76 -> %48,04/%49,66`.
   * `Hellaswag-TR`: `%59,33/%66,15 -> %59,46/%67,05` · `PIQA-TR`: `%71,71/%72,36 -> %73,29/%73,94` (unutma gözlenmedi).

---

## 12. Topluluk `Bilge-9B` İnce Ayarlı Modellerinin BF16 Karşılaştırması (5 Model · A100)

5 açık `Bilge-9B-base` türevi aynı taban tamamlama protokolünde BF16 olarak ölçüldü ([`scripts/colab_bilge9b_community_eval.py`](../scripts/colab_bilge9b_community_eval.py), [`reports/bilge9b_community_finetunes_bf16.json`](bilge9b_community_finetunes_bf16.json)):

| Model (BF16) | ARC-C (`acc / norm`) | ARC-MC | Hellaswag-TR (`acc / norm`) | PIQA-TR (`acc / norm`) | GSM8K-TR (`strict / flex`, 5s) | TurkishMMLU (`0s / 5s`) |
|---|---:|---:|---:|---:|---:|---:|
| `BILGEM-AI/Bilge-9B-base` *(taban)* | 44,62% / 46,76% | 68,86% | **59,33% / 66,15%** | 71,71% / 72,36% | 57,77% / 58,00% | 39,89% / 46,44% |
| `merterbak/Kivilcim-Bilge-9B-Instruct-TR` | 45,99% / 46,67% | 73,38% | 52,45% / 58,43% | 73,12% / 73,12% | **64,14% / 64,22%** | **47,00%** / 46,78% |
| `DenizDius/Bilge-9B-Talimat` | 44,37% / 46,76% | 70,48% | 54,76% / 61,07% | 72,42% / 73,07% | 60,05% / 61,18% | 46,11% / **48,33%** |
| `AlperKTS/KTS-Bilge-9B-Reasoning` | 44,20% / 47,53% | 68,34% | 55,79% / 62,42% | 72,52% / 73,39% | 56,41% / 56,41% | 41,11% / 46,33% |
| `AlperKTS/KTS-Bilge-9B-Sohbet` | **46,67% / 47,87%** | **73,46%** | 55,08% / 61,97% | 72,47% / **74,16%** | 60,80% / 60,73% | 45,33% / 47,89% |
| `tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2` | 44,88% / 47,78% | 70,82% | 57,40% / 63,71% | 72,09% / 73,45% | 58,83% / 58,98% | 41,56% / 47,67% |

*Not: Karşılaştırılabilirlik için tüm modeller `Bilge-9B-base` ile aynı taban tamamlama istemiyle (model-özel sohbet şablonu veya akıl yürütme etiketi uygulanmadan) ölçüldü.*

---

## 13. `BILGEM-AI/Bilge-embedding-1B` GGUF / `llama.cpp` Desteği

`ggml-org/llama.cpp#35824` ile `conversion/llama.py` içinde çift yönlü `LlamaModel` (`is_causal: false`) embedding modellerinin `LLAMA_EMBED` olarak dönüştürülmesi, `rope_freqs.weight` eşleme hatasının giderilmesi ve `1_Pooling/config.json` havuzlama bilgisinin yazılması sağlandı. `macOS arm64 Metal` üzerinde `llama-embedding` çıktıları PyTorch FP32 `SentenceTransformer` referansıyla doğrulandı (`GGUF F16` en düşük kosinüs `1.000000`, `Q8_0` `0.999949`, `Q4_K_M` `0.993256`).

---

## 14. `Bilge-embedding-1B` Kurumsal RAG Sıkıştırma ve 512–16K Uzun Belge Retrieval Analizi

4 resmî Türkçe MTEB Retrieval görevinde (`TurkishRAGEval_Passages`, `TurHistQuadRetrieval`, `BelebeleRetrieval_TR`, `XQuADRetrieval_TR`) 5 model BF16 ile ölçüldü ([`bilge_embed_enterprise_rag.json`](bilge_embed_enterprise_rag.json), [`bilge_embed_longctx_v2.json`](bilge_embed_longctx_v2.json)):

* **1-bit Binary sıkıştırma (32× daha az RAM):** `Bilge-embedding-1B` 1 milyon vektörde `8,19 GB -> 0,256 GB` bellekle `%80,59` nDCG@10 verdi (FP32 `%80,18`'in üzerinde; 3,2× büyük `Qwen3-Embedding-4B` binary `%80,54`'ü geçip `5,0×` hızlı: `465` vs `93 belge/sn`). Aynı 1-bit sıkıştırmada `multilingual-e5-large-instruct` `%79,25 -> %59,04` (`-20,2` puan) ve `bge-m3` `%78,56 -> %75,34` (`-3,2` puan) düştü.
* **Matryoshka / Int8:** `1024d` FP32 `%80,20` (kayıpsız, 2× küçük), `512d` FP32 `%79,22` (`Qwen3-4B` `512d` `%79,16`'dan yüksek), `Int8` `%80,17`.
* **Uzun belge (`Belebele_TR` paragrafı + Vikipedi samanlığı, 100 belge):** `Bilge-embedding-1B` paragraf–`2K` aralığında tüm modellerin önünde (`%99,4 -> %56,6 @ 512 -> %38,6 @ 1K -> %24,4 @ 2K`; 512 tokende `Qwen3-4B`'ye `+14,5` puan fark). `4K–16K`'da mean-pooling seyrelmesiyle tek-vektör retrieval düştüğünden (`%12,3 -> %10,7 -> %5,0`), `150–512` token parçalama + 1-bit Binary en verimli mimari olarak ölçüldü.

---

## 15. `Bilge-gemma3-27b-translate` Çift Yönlü (`EN↔TR`) ve Uzun Paragraf Denetimi (4 Model)

`FLORES-200 devtest` (`1.012×2`), `NTREX-128` (`600×2`) ve 5 cümlelik haber paragraflarında (`100×2`) 4 model karşılaştırıldı ([`bilge27b_translate_full_eval.json`](bilge27b_translate_full_eval.json)):

* **`TR->EN` liderliği:** `Bilge-gemma3-27b-translate` (`NF4`) model kartında yer almayan `TR->EN` yönünde taban `Gemma-3-27B-it`'i `FLORES`'ta `+2,32` BLEU (`40,53` vs `38,21`), `NTREX`'te `+4,71` BLEU (`36,51` vs `31,80`), uzun paragraflarda `+4,90` BLEU (`33,46` vs `28,56`) geçti.
* **Uzun paragraf dayanıklılığı:** `NLLB-200-3.3B` 5 cümlelik paragraflarda `%31,0` ciddi atlama ve `%6,0` tekrar döngüsüyle `13,04 / 21,06` BLEU'ya çökerken, `Bilge-27B` `%0,0` atlama ve `%0,0` döngüyle `20,75 / 33,46` BLEU korudu.

---

## 16. `Bilge-9B-base` 7 Topluluk Modeli `IFEval_tr` ve 4 Kontrollü Sıfır-Unutmalı SFT Reçetesi

`Kervan-Bilge-9B-Instruct` ve `Bitig-Bilge-9B-Instruct-Tools` eklenerek 7 topluluk modelinin tamamı BF16 + 350 soruluk deterministik Türkçe `IFEval_tr` üzerinde ölçüldü ([`bilge9b_zeroforget_sft.json`](bilge9b_zeroforget_sft.json)):

* **7/7 topluluk modelinde unutma:** `Kervan` (`IFEval %64,0`, `GSM8K %66,79`, `TrMMLU %49,22/%49,44`, `HS %60,62`, `-5,53`), `Kivilcim` (`IFEval %56,9`, `HS %58,43`, `-7,72`), `Talimat` (`IFEval %44,0`, `HS %61,07`, `-5,08`), `RaceOfTech` (`%35,7`), `KTS-Reasoning` (`%35,4`), `Bitig` (`%34,6`), `KTS-Sohbet` (`%34,3`).
* **4 kontrollü BF16 LoRA (`r=32`) SFT reçetesi:**
  1. `Reçete A` (tam dizi kaybı, 3,2K temiz TR): `HS %67,12` (unutma yok) ama `TrMMLU 0s %36,44` (`-3,45`), `GSM8K %54,44` (`-3,33`), `IFEval %23,4`.
  2. `Reçete B` (yalnız-asistan kaybı): `TrMMLU 0s %36,44 -> %42,44` (`+6,00` puan), `ARC-MC %71,42`, `PIQA %73,83`, `IFEval %25,4`, `HS %66,02`.
  3. `Reçete C` (`+ %20 BILGE-Wiki-Tr-Plus` / `BILGE-Synthetic-Math` replay): `GSM8K %54,21 -> %57,16` (`+2,95` puan geri kazanım), `HS %66,99` (`+0,84`).
  4. `Reçete D` (`WiSE-FT 0.7 × C + 0.3 × Taban`, ek eğitim `0 sn`): `IFEval %24,0 -> %30,6` (`+6,6` puan; inst-strict `%36,6`), `TrMMLU 0s %40,67`, `HS %66,22` (`+0,07`), `PIQA %73,07` (`+0,71`).

