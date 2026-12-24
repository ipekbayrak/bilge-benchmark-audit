#!/usr/bin/env python3
"""
Controlled apples-to-apples BF16 comparison of Qwen/Qwen3-8B-Base vs BILGEM-AI/Bilge-9B-base
using the exact same open lm-evaluation-harness tasks (bilge_tr) and repetition_penalty=1.0,
plus exact tokenizer efficiency comparison across all 5,883 Turkish benchmark questions.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/tmp/bilge_qwen_cmp_out"))
WORK_ROOT = Path(os.environ.get("WORK_ROOT", "/content/work"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensure required packages
pkgs = []
for mod, pkg in [
    ("transformers", "transformers>=5.0.0"),
    ("lm_eval", "lm-eval>=0.4.8"),
    ("datasets", "datasets>=3.0.0"),
    ("accelerate", "accelerate>=1.0.0"),
]:
    try:
        m = __import__(mod)
        if mod == "transformers" and int(m.__version__.split(".")[0]) < 5:
            pkgs.append(pkg)
    except ImportError:
        pkgs.append(pkg)
if pkgs:
    uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
    cmd = ["uv", "pip", "install", "--system", "-q", "-U", *pkgs] if uv.returncode == 0 else [sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs]
    subprocess.run(cmd, check=True)

import datasets
import torch
import transformers
import lm_eval
from transformers import AutoTokenizer

gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
print(f"GPU: {gpu_name} ({vram_gb} GB VRAM) | transformers={transformers.__version__} | lm_eval={lm_eval.__version__}")

# 1. Exact Tokenizer Efficiency Comparison across ALL 5,883 Turkish benchmark questions
print("\n=== 1. Tokenizer Efficiency Comparison across all 5,883 Turkish benchmark prompts ===")
tok_bilge = AutoTokenizer.from_pretrained("BILGEM-AI/Bilge-9B-base")
tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-Base")

bench_texts = {
    "ARC-Challenge-TR": [r["question translated"] for r in datasets.load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")],
    "Hellaswag-TR": [r["question"] for r in datasets.load_dataset("BILGEM-AI/Hellaswag-TR", split="validation")],
    "PIQA-TR": [f"{r['goal_tr']} {r['sol1_tr']} {r['sol2_tr']}" for r in datasets.load_dataset("BILGEM-AI/PIQA-TR", split="validation")],
    "GSM8K-TR": [r["question translated"] for r in datasets.load_dataset("BILGEM-AI/GSM8K-TR", split="test")],
}

tok_stats = {}
tot_words = tot_chars = tot_b = tot_q = 0
for bname, texts in bench_texts.items():
    words = sum(len(t.split()) for t in texts)
    chars = sum(len(t) for t in texts)
    b_toks = sum(len(ids) for ids in tok_bilge(texts, add_special_tokens=False)["input_ids"])
    q_toks = sum(len(ids) for ids in tok_qwen(texts, add_special_tokens=False)["input_ids"])
    tot_words += words
    tot_chars += chars
    tot_b += b_toks
    tot_q += q_toks
    tok_stats[bname] = {
        "n_items": len(texts),
        "words": words,
        "bilge_tokens": b_toks,
        "qwen3_tokens": q_toks,
        "bilge_tok_per_word": round(b_toks / words, 3),
        "qwen3_tok_per_word": round(q_toks / words, 3),
        "qwen3_vs_bilge_ratio": round(q_toks / b_toks, 3),
    }

tok_stats["TOTAL_5883"] = {
    "n_items": sum(len(v) for v in bench_texts.values()),
    "words": tot_words,
    "chars": tot_chars,
    "bilge_tokens": tot_b,
    "qwen3_tokens": tot_q,
    "bilge_tok_per_word": round(tot_b / tot_words, 3),
    "qwen3_tok_per_word": round(tot_q / tot_words, 3),
    "qwen3_vs_bilge_ratio": round(tot_q / tot_b, 3),
    "bilge_token_savings_pct": round((1 - tot_b / tot_q) * 100, 2),
}
print(json.dumps(tok_stats, ensure_ascii=False, indent=2))
(OUT_DIR / "tokenizer_5883_comparison.json").write_text(json.dumps(tok_stats, ensure_ascii=False, indent=2), encoding="utf-8")

# 2. Controlled BF16 lm-eval on Qwen/Qwen3-8B-Base across all 5 tasks
MODEL_ID = "Qwen/Qwen3-8B-Base"
INCLUDE_PATH = str(WORK_ROOT / "lm_eval_tasks" / "bilge_tr")
model_args = f"pretrained={MODEL_ID},dtype=bfloat16,trust_remote_code=False"

summary = {
    "model": MODEL_ID,
    "gpu": gpu_name,
    "vram_gb": vram_gb,
    "dtype": "bfloat16",
    "results": {},
}

# Stage A: 4 multiple-choice tasks (0-shot)
print("\n=== 2. Running Qwen3-8B-Base on 4 multiple-choice tasks (0-shot, BF16) ===")
t0 = time.time()
mc_out = OUT_DIR / "qwen3_mc_0shot"
subprocess.run(
    [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--include_path", INCLUDE_PATH,
        "--tasks", "bilge_arc_challenge_tr,bilge_arc_challenge_tr_mc,bilge_hellaswag_tr,bilge_piqa_tr",
        "--num_fewshot", "0",
        "--batch_size", "auto",
        "--output_path", str(mc_out),
    ],
    check=True,
)
summary["mc_elapsed_s"] = round(time.time() - t0, 1)
for rf in sorted(mc_out.rglob("results_*.json")):
    summary["results"].update(json.loads(rf.read_text()).get("results", {}))
(OUT_DIR / "qwen3_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# Stage B: GSM8K-TR (5-shot, repetition_penalty=1.0)
print("\n=== 3. Running Qwen3-8B-Base on bilge_gsm8k_tr (5-shot, BF16, rp=1.0) ===")
t1 = time.time()
gsm_out = OUT_DIR / "qwen3_gsm8k_5shot"
subprocess.run(
    [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--include_path", INCLUDE_PATH,
        "--tasks", "bilge_gsm8k_tr",
        "--num_fewshot", "5",
        "--batch_size", "auto",
        "--gen_kwargs", "repetition_penalty=1.0",
        "--output_path", str(gsm_out),
    ],
    check=True,
)
summary["gsm8k_elapsed_s"] = round(time.time() - t1, 1)
for rf in sorted(gsm_out.rglob("results_*.json")):
    summary["results"].update(json.loads(rf.read_text()).get("results", {}))

(OUT_DIR / "qwen3_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n=== QWEN3-8B-BASE EVAL SUMMARY ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))
