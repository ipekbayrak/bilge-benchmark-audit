#!/usr/bin/env python3
"""Run BILGEM-AI Turkish benchmarks on Colab GPU via lm-evaluation-harness
and compute audit-aware (raw vs. cleaned subset) diagnostics.

Usage (via colabjob.py):
  colabjob.py run scripts/colab_run_eval.py -- --tasks bilge_arc_challenge_tr,bilge_hellaswag_tr,bilge_piqa_tr --num_fewshot 0
  colabjob.py launch scripts/colab_run_eval.py --name gsm8k_5shot -- --tasks bilge_gsm8k_tr --num_fewshot 5
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import torch

OUT_DIR = Path(os.environ.get("OUT_DIR", "/tmp/bilge_eval_out"))
WORK_ROOT = Path(os.environ.get("WORK_ROOT", "/content/work"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
parser.add_argument("--tasks", default="bilge_arc_challenge_tr,bilge_hellaswag_tr,bilge_piqa_tr")
parser.add_argument("--num_fewshot", type=int, default=0)
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--batch_size", default="auto")
parser.add_argument("--include_path", default=str(WORK_ROOT / "lm_eval_tasks" / "bilge_tr"))
parser.add_argument("--gen_kwargs", default=None, help="Optional override e.g. repetition_penalty=1.0")
args = parser.parse_args()

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram_gb = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    if torch.cuda.is_available()
    else 0.0
)
bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
dtype = "bfloat16" if (vram_gb >= 22 and bf16_ok) else "float16"

model_args = f"pretrained={args.model},dtype={dtype},trust_remote_code=False"
if vram_gb < 22 and torch.cuda.is_available():
    model_args += ",load_in_4bit=True"

lm_out = OUT_DIR / "lm_eval_raw"
cmd = [
    sys.executable, "-m", "lm_eval",
    "--model", "hf",
    "--model_args", model_args,
    "--include_path", args.include_path,
    "--tasks", args.tasks,
    "--num_fewshot", str(args.num_fewshot),
    "--batch_size", str(args.batch_size),
    "--log_samples",
    "--output_path", str(lm_out),
]
if args.limit is not None:
    cmd += ["--limit", str(args.limit)]
if args.gen_kwargs:
    cmd += ["--gen_kwargs", args.gen_kwargs]

print("Hardware:", gpu_name, f"({vram_gb} GB VRAM, dtype={dtype})")
print("Running:", " ".join(shlex.quote(c) for c in cmd))
t0 = time.time()
subprocess.run(cmd, check=True)
elapsed = round(time.time() - t0, 1)
print(f"lm_eval completed in {elapsed}s")

# Parse results and run audit-aware analysis
res_files = sorted(lm_out.rglob("results_*.json"))
summary = {
    "model": args.model,
    "tasks": args.tasks,
    "num_fewshot": args.num_fewshot,
    "limit": args.limit,
    "dtype": dtype,
    "gpu": gpu_name,
    "vram_gb": vram_gb,
    "elapsed_seconds": elapsed,
    "results": {},
    "audit_impact": {},
}
if res_files:
    raw_res = json.loads(res_files[-1].read_text(encoding="utf-8"))
    summary["results"] = raw_res.get("results", {})
    summary["versions"] = raw_res.get("versions", {})
    summary["n_samples"] = raw_res.get("n-samples", {})

# Check audited defective rows in Hellaswag-TR and PIQA-TR
hs_defective_ids = {
    "tr_hellaswag-validation-0508",
    "tr_hellaswag-validation-0131",
    "tr_hellaswag-validation-1274",
}
hs_dup_ids = {
    "tr_hellaswag-validation-0441", "tr_hellaswag-validation-0447", "tr_hellaswag-validation-0454",
    "tr_hellaswag-validation-0455", "tr_hellaswag-validation-0528", "tr_hellaswag-validation-0621",
    "tr_hellaswag-validation-0738", "tr_hellaswag-validation-1251", "tr_hellaswag-validation-1317",
    "tr_hellaswag-validation-1421", "tr_hellaswag-validation-1423",
}
for sf in sorted(lm_out.rglob("samples_bilge_hellaswag_tr_*.jsonl")):
    rows = [json.loads(l) for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]
    if rows:
        raw_acc = sum(r.get("acc", 0) for r in rows) / len(rows) * 100
        raw_acc_n = sum(r.get("acc_norm", 0) for r in rows) / len(rows) * 100
        clean = [r for r in rows if r.get("doc", {}).get("id") not in (hs_defective_ids | hs_dup_ids)]
        clean_acc = sum(r.get("acc", 0) for r in clean) / len(clean) * 100 if clean else 0
        clean_acc_n = sum(r.get("acc_norm", 0) for r in clean) / len(clean) * 100 if clean else 0
        row508 = [r for r in rows if r.get("doc", {}).get("id") == "tr_hellaswag-validation-0508"]
        summary["audit_impact"]["bilge_hellaswag_tr"] = {
            "raw_n": len(rows),
            "raw_acc": round(raw_acc, 2),
            "raw_acc_norm": round(raw_acc_n, 2),
            "length_norm_gap_pts": round(raw_acc_n - raw_acc, 2),
            "clean_n": len(clean),
            "clean_acc": round(clean_acc, 2),
            "clean_acc_norm": round(clean_acc_n, 2),
            "row_0508_gold_collision": (
                {"acc": row508[0].get("acc"), "acc_norm": row508[0].get("acc_norm")}
                if row508 else None
            ),
        }

for sf in sorted(lm_out.rglob("samples_bilge_piqa_tr_*.jsonl")):
    rows = [json.loads(l) for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()]
    if rows:
        raw_acc = sum(r.get("acc", 0) for r in rows) / len(rows) * 100
        raw_acc_n = sum(r.get("acc_norm", 0) for r in rows) / len(rows) * 100
        clean = [r for r in rows if r.get("doc_id") != 875]
        clean_acc = sum(r.get("acc", 0) for r in clean) / len(clean) * 100 if clean else 0
        clean_acc_n = sum(r.get("acc_norm", 0) for r in clean) / len(clean) * 100 if clean else 0
        row875 = [r for r in rows if r.get("doc_id") == 875]
        summary["audit_impact"]["bilge_piqa_tr"] = {
            "raw_n": len(rows),
            "raw_acc": round(raw_acc, 2),
            "raw_acc_norm": round(raw_acc_n, 2),
            "clean_n": len(clean),
            "clean_acc": round(clean_acc, 2),
            "clean_acc_norm": round(clean_acc_n, 2),
            "row_875_identical_options": (
                {"acc": row875[0].get("acc"), "acc_norm": row875[0].get("acc_norm")}
                if row875 else None
            ),
        }

(OUT_DIR / "eval_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("=== EVAL SUMMARY ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))
