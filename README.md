# BİLGE Turkish Benchmark Audit & `lm-evaluation-harness` Suite

Data quality audit script, `lm-evaluation-harness` task definitions, and BF16 evaluation logs for `BILGEM-AI/Bilge-9B-base` and the five `BILGEM-AI` Turkish benchmark datasets.

> *Built with Bilge / Bilge ile geliştirilmiştir.* Independent community work under the Bilge Community License (`bilge-community-1.0`); not affiliated with TÜBİTAK BİLGEM.

## Repository Contents

| Path | Description |
|---|---|
| [`scripts/audit_benchmarks.py`](scripts/audit_benchmarks.py) | Zero-dependency Python audit script for all 5 `BILGEM-AI` benchmark datasets. |
| [`reports/BILGEM_BENCHMARK_AUDIT_REPORT.md`](reports/BILGEM_BENCHMARK_AUDIT_REPORT.md) | Audit findings (row indices, IDs, byte counts) and full BF16 evaluation results. |
| [`lm_eval_tasks/bilge_tr/`](lm_eval_tasks/bilge_tr/) | `lm-evaluation-harness` YAML tasks and `utils.py` for `ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`, and `GSM8K-TR`. |
| [`notebooks/bilge_9b_eval_colab.ipynb`](notebooks/bilge_9b_eval_colab.ipynb) | Self-contained Google Colab notebook for tokenizer checks and BF16 evaluation. |
| [`tools/cloud/colabjob.py`](tools/cloud/colabjob.py) | CLI job runner wrapping `colab` CLI with SHA-256 verified output retrieval (`tools/cloud/LEDGER.jsonl`). |

## BF16 Results (`BILGEM-AI/Bilge-9B-base`)

Evaluated on `NVIDIA L4 (22 GB VRAM, BF16)` with `transformers 5.27.1` and `lm-eval 0.4.13` (`sha: e7579703dd60`):

| Task | Split (`n`) | Protocol | `acc` / `strict` | `acc_norm` / `flexible` | Model Card |
|---|---:|---|---:|---:|---:|
| `bilge_arc_challenge_tr` | `test` (1,172) | 0-shot Cloze | 44.62% | 46.76% | 54.35% |
| `bilge_arc_challenge_tr_mc` | `test` (1,172) | 0-shot MC (A/B/C/D) | 68.86% | 68.86% | 54.35% |
| `bilge_hellaswag_tr` | `val` (1,554) | 0-shot Continuation | 59.33% | 66.15% | 58.40% |
| `bilge_piqa_tr` | `val` (1,838) | 0-shot | 71.71% | 72.36% | 72.91% |
| `bilge_gsm8k_tr` | `test` (1,319) | 5-shot CoT (`repetition_penalty=1.0`) | 57.77% | 58.00% | 51.48% |

With the default `generation_config.json` (`repetition_penalty=1.1`), 5-shot greedy `GSM8K-TR` (`n=20`) scored `0.00%` (0/20); overriding `repetition_penalty=1.0` scored `75.00%` (15/20) on the same 20 items and `57.77%` (762/1,319) on the full test split.

### Controlled 3-Model BF16 Comparison (0-shot, Identical Tasks, `NVIDIA L4`)

| Task (`n`) | `Bilge-9B-base` | `glm-4-9b-hf` | `Qwen3-8B-Base` |
|---|---:|---:|---:|
| `bilge_arc_challenge_tr` (`acc` / `acc_norm`, 1,172) | 44.62% / 46.76% | 41.13% / 44.45% | 42.58% / 44.20% |
| `bilge_arc_challenge_tr_mc` (`acc`, 1,172) | 68.86% | 79.52% | 83.53% |
| `bilge_hellaswag_tr` (`acc` / `acc_norm`, 1,554) | 59.33% / 66.15% | 57.59% / 63.96% | 51.22% / 59.20% |
| `bilge_piqa_tr` (`acc` / `acc_norm`, 1,838) | 71.71% / 72.36% | 66.05% / 66.05% | 62.89% / 62.84% |

## 4.1M Pre-Training Corpus Contamination Scan

All 4,105,891 documents across the five open `BILGEM-AI` training datasets were scanned against all five official evaluation splits (`scripts/colab_audit_corpora.py`):

- `BILGE-Synthetic-Math` (1,299,927), `BILGE-Synthetic-Stories` (1,293,368), `BILGE-Synthetic-Web` (893,729), and `Bilge-Tiny-MathQs` (310): `0` exact duplicates, `0` `<think>` leaks, `0` exact benchmark contamination.
- `BILGE-Wiki-Tr-Plus` (618,557): `0` contamination against `GSM8K-TR`, `ARC-Challenge-TR`, `PIQA-TR`, `EA-MT-1375`; `20` unique `Hellaswag-TR` reference endings appear as exact substrings in Turkish Wikipedia training articles (`4,001` exact duplicate stub/redirect entries, `0.65%`).

## Tokenizer Efficiency (All 5,883 Turkish Benchmark Prompts)

Across 188,286 words (1,355,967 characters) from `ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`, and `GSM8K-TR`:

| Tokenizer | Total Tokens | Tokens / Word | Chars / Token | Ratio vs. Bilge |
|---|---:|---:|---:|---:|
| `BILGEM-AI/Bilge-9B-base` | 286,222 | 1.52 | 4.74 | 1.00× |
| `zai-org/glm-4-9b-hf` | 476,298 | 2.53 | 2.85 | 1.66× |
| `Qwen/Qwen3-8B-Base` | 480,140 | 2.55 | 2.82 | 1.68× |

## Long-Context Turkish Needle-in-a-Haystack (`Bilge-9B-base`, BF16)

Evaluated on `NVIDIA RTX PRO 6000 Blackwell Server Edition (95 GB VRAM, BF16, SDPA)` using Turkish Wikipedia haystacks (`BILGE-Wiki-Tr-Plus`), 3 fictional Turkish facts × 5 depths (`10%–90%`), `0K` control `3/3` (`scripts/colab_long_context_niah.py`):

| Context (Tokens) | Accuracy | Depths (`10% / 30% / 50% / 70% / 90%`) | Mean Latency | Peak VRAM |
|---:|---:|---|---:|---:|
| 2,048 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0.28s | 17.34 GB |
| 4,096 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0.52s | 17.87 GB |
| 8,192 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 0.74s | 18.89 GB |
| 16,384 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 1.65s | 20.91 GB |
| 24,576 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 2.47s | 22.94 GB |
| 32,768 | 100.0% (15/15) | 3/3 · 3/3 · 3/3 · 3/3 · 3/3 | 3.37s | 24.98 GB |
| 38,912 | 86.7% (13/15) | 1/3 · 3/3 · 3/3 · 3/3 · 3/3 | 4.15s | 26.47 GB |

## `Bilge-9B-base` Quantization Benchmark (`5,883` Questions, `NVIDIA L4`)

Evaluated under the exact same `lm-evaluation-harness` tasks (`EleutherAI/lm-evaluation-harness#5005`, `GSM8K-TR` 5-shot `repetition_penalty=1.0`, `scripts/colab_bilge9b_quant_v2.py`, [`reports/bilge9b_quant_complete.json`](reports/bilge9b_quant_complete.json)):

| Variant | Loaded VRAM | ARC-TR Cloze (`acc / norm`) | ARC-TR MC | Hellaswag-TR (`acc / norm`) | PIQA-TR (`acc / norm`) | GSM8K-TR (`strict / flex`) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (baseline) | ~18.1 GB | 44.62% / 46.76% | 68.86% | 59.33% / 66.15% | 71.71% / 72.36% | 57.77% / 58.00% |
| 8-bit (`LLM.int8`) | 9.52 GB | 44.03% / 46.08% | 67.83% | 59.07% / 66.47% | 71.38% / 72.52% | 57.09% / 57.24% |
| GPTQ w4/w8 (`KanKilic`) | 6.72 GB | 43.34% / 47.27% | 67.32% | 59.01% / 66.86% | 71.38% / 73.39% | 55.27% / 55.19% |
| 4-bit (`NF4` double-quant) | 5.97 GB | 43.69% / 45.31% | 70.05% | 57.85% / 65.70% | 71.27% / 72.25% | 54.74% / 54.81% |

## Native Turkish Curriculum Benchmark (`AYueksel/TurkishMMLU`, 900 Questions, BF16)

9 Turkish subjects × 100 test questions (0-shot and 5-shot using official `dev` split, `A–E` log-likelihood, [`reports/turkishmmlu_bf16_3models.json`](reports/turkishmmlu_bf16_3models.json)):

| Model | 0-shot (`n=900`) | 5-shot (`n=900`) |
|---|---:|---:|
| `BILGEM-AI/Bilge-9B-base` | 39.89% | 46.44% |
| `zai-org/glm-4-9b-hf` | 54.44% | 57.56% |
| `Qwen/Qwen3-8B-Base` | 59.89% | 66.00% |

### Knowledge vs. Format Ablation (`Bilge-9B-base`, `NVIDIA A100`, [`reports/bilge9b_knowledge_vs_format.json`](reports/bilge9b_knowledge_vs_format.json))

Three controlled diagnostics on `AYueksel/TurkishMMLU` (`scripts/colab_bilge9b_knowledge_vs_format.py`):

1. **Cloze scoring (full option text, no `A–E` letters, BF16):** `Bilge-9B-base` `22.89%` raw / `26.33%` tok-norm vs `glm-4-9b-hf` `26.67%` / `28.89%` vs `Qwen3-8B-Base` `32.89%` / `34.67%`.
2. **5-way cyclic choice-order permutation (4,500 passes, BF16):** `Bilge-9B-base` shows strong `A/C` prior bias (`A: 29.6%`, `B: 21.9%`, `C: 28.1%`, `D: 11.5%`, `E: 8.8%`) and `14.78%` 5-shift content consistency (vs `Qwen3-8B-Base` `46.78%`). Cyclic log-prob debiasing alone lifts `Bilge-9B-base` from `40.89%` to `44.78%` (`+3.89` pts; `Qwen3-8B-Base` `60.22% -> 64.67%`).
3. **Zero-overlap format-only QLoRA (1,200 examples from 21 disjoint `malhajar/mmlu_tr-v0.2` subjects, answer-token-only loss, NF4):** lifts `Bilge-9B-base` on `TurkishMMLU 0-shot` from `39.89%` to `48.78%` (`+8.89` pts; `5-shot: 47.22%`) and `ARC-TR MC` from `68.86%` to `76.02%` (`+7.16` pts) with no forgetting on `ARC-TR Cloze` (`48.04% / 49.66%`), `Hellaswag-TR` (`59.46% / 67.05%`), or `PIQA-TR` (`73.29% / 73.94%`).

## Community `Bilge-9B-base` Fine-Tunes Comparison (BF16, `NVIDIA A100`)

5 public safetensors fine-tunes evaluated in BF16 under the identical base completion protocol (`scripts/colab_bilge9b_community_eval.py`, [`reports/bilge9b_community_finetunes_bf16.json`](reports/bilge9b_community_finetunes_bf16.json)):

| Model (BF16) | ARC-C (`acc / norm`) | ARC-MC | Hellaswag-TR (`acc / norm`) | PIQA-TR (`acc / norm`) | GSM8K-TR (`strict / flex`, 5s) | TurkishMMLU (`0s / 5s`) |
|---|---:|---:|---:|---:|---:|---:|
| `BILGEM-AI/Bilge-9B-base` *(base)* | 44.62% / 46.76% | 68.86% | **59.33% / 66.15%** | 71.71% / 72.36% | 57.77% / 58.00% | 39.89% / 46.44% |
| `merterbak/Kivilcim-Bilge-9B-Instruct-TR` | 45.99% / 46.67% | 73.38% | 52.45% / 58.43% | 73.12% / 73.12% | **64.14% / 64.22%** | **47.00%** / 46.78% |
| `DenizDius/Bilge-9B-Talimat` | 44.37% / 46.76% | 70.48% | 54.76% / 61.07% | 72.42% / 73.07% | 60.05% / 61.18% | 46.11% / **48.33%** |
| `AlperKTS/KTS-Bilge-9B-Reasoning` | 44.20% / 47.53% | 68.34% | 55.79% / 62.42% | 72.52% / 73.39% | 56.41% / 56.41% | 41.11% / 46.33% |
| `AlperKTS/KTS-Bilge-9B-Sohbet` | **46.67% / 47.87%** | **73.46%** | 55.08% / 61.97% | 72.47% / **74.16%** | 60.80% / 60.73% | 45.33% / 47.89% |
| `tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2` | 44.88% / 47.78% | 70.82% | 57.40% / 63.71% | 72.09% / 73.45% | 58.83% / 58.98% | 41.56% / 47.67% |

*Note: Evaluated with the base completion prompt (without model-specific chat templates or reasoning tags) for direct comparability against `Bilge-9B-base`.*

## `BILGEM-AI/Bilge-embedding-1B` Official MTEB Turkish Suite (23 Tasks, BF16)

Registered in [`embeddings-benchmark/mteb#6550`](https://github.com/embeddings-benchmark/mteb/pull/6550) with official results submitted in [`embeddings-benchmark/results#965`](https://github.com/embeddings-benchmark/results/pull/965) ([`reports/mteb_bilge_embedding_1b_23tasks.json`](reports/mteb_bilge_embedding_1b_23tasks.json)):

- **`MTEB(Multilingual, v2.2)` Turkish / TR-EN (10 tasks):** Mean (task) `82.53%` | Mean (task type) `78.32%`
- **All 23 Turkish MTEB tasks:** Mean (task) `73.11%` | Mean (task type) `73.59%` (`BitextMining` `93.54%`, `PairClassification` `83.19%`, `STS` `74.81%`, `Classification` `68.41%`, `Retrieval` `66.96%`, `Clustering` `54.66%`)

## `BILGEM-AI/Bilge-gemma3-27b-translate` Quantization on `EA-MT-Benchmark-1375`

Evaluated on all 1,375 EN→TR items (`NVIDIA A100-SXM4-40GB`, `do_sample=False`, `batch_size=32`, [`reports/eamt_27b_summary.json`](reports/eamt_27b_summary.json)):

| Variant | Loaded / Peak VRAM | Throughput | M-ETA (`1,375`) | chrF++ | BLEU |
|---|---:|---:|---:|---:|---:|
| BF16 *(model card)* | ~54 GB / — | — | 43.93% (604) | — | — |
| 8-bit (`LLM.int8`) | 26.89 / 29.02 GB | 2.85 sent/s | 43.35% (596) | 69.85 | 47.27 |
| 4-bit (`NF4` double-quant) | 15.16 / 16.81 GB | 6.97 sent/s | 43.13% (593) | 68.73 | 44.78 |

## `BILGEM-AI/TURPAT-Logo-3K` Triplet Integrity Audit

Full pixel SHA-256 scan of all 3,074 triplets (9,222 RGB images, 8,475 unique images, [`reports/turpat_logo_3k_audit.json`](reports/turpat_logo_3k_audit.json)): `0` corrupt images, `2` `anchor_img == negative_img` rows (`train[3063]`, `train[3065]`), `3` exact duplicate triplet pairs (`(449,450)`, `(356,897)`, `(2798,2800)`), and `37` `anchor_img == positive_img` rows.

## Related Upstream PRs and Hugging Face Discussions

- `EleutherAI/lm-evaluation-harness` PR #5005: https://github.com/EleutherAI/lm-evaluation-harness/pull/5005
- `embeddings-benchmark/mteb` PR #6550: https://github.com/embeddings-benchmark/mteb/pull/6550
- `embeddings-benchmark/results` PR #965: https://github.com/embeddings-benchmark/results/pull/965
- `tubitak-bilgem-yte/TURPAT-Logo-3K-Eval` PR #1: https://github.com/tubitak-bilgem-yte/TURPAT-Logo-3K-Eval/pull/1
- `ggml-org/llama.cpp` PR #35824 (`Bilge-embedding-1B` GGUF support): https://github.com/ggml-org/llama.cpp/pull/35824
- `BILGEM-AI/Bilge-embedding-1B` Discussion #10: https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/discussions/10
- `BILGEM-AI/Bilge-gemma3-27b-translate` Discussion #5 comment: https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate/discussions/5
- `BILGEM-AI/Bilge-9B-base` PR #9 comment: https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/9
- `BILGEM-AI/Bilge-9B-base` Discussion #25 (lm-eval + 3-model BF16 + tokenizer): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/25
- `BILGEM-AI/Bilge-9B-base` Discussion #27 (2K–38K NIAH): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/27
- `BILGEM-AI/Bilge-9B-base` Discussion #29 (Quantization): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/29
- `BILGEM-AI/Bilge-9B-base` Discussion #30 (TurkishMMLU + Knowledge vs. Format ablation): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/30
- `BILGEM-AI/Bilge-9B-base` Discussion #31 (5 community fine-tunes BF16 comparison): https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/31
- `BILGEM-AI/ARC-Challenge-TR` PR #3: https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/discussions/3
- `BILGEM-AI/PIQA-TR` PR #2: https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/discussions/2
- `BILGEM-AI/Hellaswag-TR` Discussion #6: https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/discussions/6
- `BILGEM-AI/GSM8K-TR` Discussion #2: https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/discussions/2
- `BILGEM-AI/BILGE-Wiki-Tr-Plus` Discussion #3: https://huggingface.co/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus/discussions/3
- `BILGEM-AI/TURPAT-Logo-3K` Discussion #2: https://huggingface.co/datasets/BILGEM-AI/TURPAT-Logo-3K/discussions/2

## Quickstart

```bash
# 1. Run 5-dataset audit locally (no GPU or HF token required)
python3 scripts/audit_benchmarks.py

# 2. Run all 4 benchmarks via lm-evaluation-harness
pip install -U "transformers>=5.0.0" "lm-eval>=0.4.8" "datasets>=3.0.0" "accelerate>=1.0.0"
lm_eval --model hf \
  --model_args pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16 \
  --include_path ./lm_eval_tasks/bilge_tr \
  --tasks bilge_tr \
  --batch_size auto \
  --log_samples \
  --output_path ./results/bilge_9b_base
```
