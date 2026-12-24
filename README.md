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
