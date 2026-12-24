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

## Related Hugging Face PRs and Discussions

- `BILGEM-AI/ARC-Challenge-TR` PR #3: https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/discussions/3
- `BILGEM-AI/PIQA-TR` PR #2: https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/discussions/2
- `BILGEM-AI/Bilge-9B-base` PR #9 comment: https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/9
- `BILGEM-AI/Bilge-9B-base` Discussion #25: https://huggingface.co/BILGEM-AI/Bilge-9B-base/discussions/25
- `BILGEM-AI/Hellaswag-TR` Discussion #6: https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/discussions/6
- `BILGEM-AI/GSM8K-TR` Discussion #2: https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/discussions/2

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
