# BİLGE Turkish Benchmark Audit & `lm-evaluation-harness` Suite

Open-source quality audit toolkit, standardized **`lm-evaluation-harness`** task definitions, and reproducible **Google Colab Pro+** evaluation notebook for **TÜBİTAK BİLGEM's `BILGEM-AI`** Turkish foundation models and official Turkish benchmarks.

> **Attribution:** *Built with Bilge / Bilge ile geliştirilmiştir.*  
> This is an independent community contribution compliant with the [Bilge Community License (`bilge-community-1.0`)](https://www.bilge.gov.tr/). It is not officially affiliated with TÜBİTAK BİLGEM.

---

## What's Inside

| Path | Purpose |
|---|---|
| [`scripts/audit_benchmarks.py`](scripts/audit_benchmarks.py) | Zero-dependency Python audit script checking all 5 official `BILGEM-AI` benchmark datasets (schema hygiene, duplicates, identical choices, gold consistency, length bias). |
| [`reports/BILGEM_BENCHMARK_AUDIT_REPORT.md`](reports/BILGEM_BENCHMARK_AUDIT_REPORT.md) | Verified audit report with exact row indices, IDs, byte counts, and actionable fix proposals. |
| [`lm_eval_tasks/bilge_tr/`](lm_eval_tasks/bilge_tr/) | Drop-in `EleutherAI/lm-evaluation-harness` YAML tasks + `utils.py` for `ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`, and `GSM8K-TR`. |
| [`notebooks/bilge_9b_eval_colab.ipynb`](notebooks/bilge_9b_eval_colab.ipynb) | Self-contained Google Colab Pro+ (A100/L4 BF16, T4 4-bit auto-fallback) notebook for tokenizer diagnostics + full 4-benchmark evaluation + raw vs. cleaned score comparison. |
| [`tools/cloud/colabjob.py`](tools/cloud/colabjob.py) | Auditable CLI runner on top of Google's official `colab` CLI (GPU fallback, SHA-256 verified output retrieval, `LEDGER.jsonl`). |
| [`submissions/hf_discussions_and_email.md`](submissions/hf_discussions_and_email.md) | Ready-to-submit Hugging Face Discussion/PR drafts and `bilge@tubitak.gov.tr` technical summary template. |

---

## Verified Full-Scale BF16 Results (`BILGEM-AI/Bilge-9B-base`)

Evaluated on `NVIDIA L4 (22 GB VRAM, BF16)` with `transformers 5.27.1` and `lm-eval 0.4.13` (`sha: e7579703dd60`):

| Task | Split (`n`) | Protocol | `acc` / `strict` | `acc_norm` / `flexible` | Model Card |
|---|---:|---|---:|---:|---:|
| `bilge_arc_challenge_tr` | `test` (1,172) | 0-shot Cloze | 44.62% | 46.76% | 54.35% |
| `bilge_arc_challenge_tr_mc` | `test` (1,172) | 0-shot MC (A/B/C/D) | **68.86%** | **68.86%** | 54.35% |
| `bilge_hellaswag_tr` | `val` (1,554) | 0-shot Continuation | 59.33% | **66.15%** | 58.40% |
| `bilge_piqa_tr` | `val` (1,838) | 0-shot | 71.71% | **72.36%** | 72.91% |
| `bilge_gsm8k_tr` | `test` (1,319) | 5-shot CoT (`repetition_penalty=1.0`) | **57.77%** | **58.00%** | 51.48% |

> **Key Finding (`generation_config.json`):** Leaving the shipped `repetition_penalty: 1.1` active collapses 5-shot greedy `GSM8K-TR` from **75.0% → 0.0%** on a controlled `n=20` ablation. Explicitly setting `repetition_penalty: 1.0` restores full reasoning and yields **57.77%** across all 1,319 test questions.

---

## Quickstart

### 1. Reproduce the 5-Dataset Quality Audit Locally (No GPU or HF Token Required)
```bash
python3 scripts/audit_benchmarks.py
```

### 2. Run All 4 Official `BILGEM-AI` Benchmarks via `lm-evaluation-harness`
```bash
pip install -U "transformers>=4.51.0" "lm-eval>=0.4.8" "datasets>=3.0.0" "accelerate>=1.0.0"

lm_eval --model hf \
  --model_args pretrained=BILGEM-AI/Bilge-9B-base,dtype=bfloat16 \
  --include_path ./lm_eval_tasks/bilge_tr \
  --tasks bilge_tr \
  --batch_size auto \
  --log_samples \
  --output_path ./results/bilge_9b_base
```

### 3. Run on Google Colab Pro+ (Recommended)
1. Accept the license on [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base).
2. Add your Hugging Face Read token to Colab **Secrets** as `HF_TOKEN`.
3. Upload [`notebooks/bilge_9b_eval_colab.ipynb`](notebooks/bilge_9b_eval_colab.ipynb) to Colab, select **A100** or **L4**, and run cells 1–7.
