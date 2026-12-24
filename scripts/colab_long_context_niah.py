#!/usr/bin/env python3
"""
Turkish Long-Context Effective Window Evaluation (Needle-in-a-Haystack)
for BILGEM-AI/Bilge-9B-base (max_position_embeddings = 40,960).

Protocol:
  - Model: BILGEM-AI/Bilge-9B-base (BF16, SDPA/FlashAttention, greedy do_sample=False,
    repetition_penalty=1.0, max_new_tokens=24).
  - Haystack: Clean Turkish Wikipedia articles from BILGEM-AI/BILGE-Wiki-Tr-Plus
    (deterministic seed=42, paragraph-delimited).
  - Needles: 3 independent fictional Turkish facts (zero pre-training contamination),
    formatted for base-model text completion (no chat template).
  - Control: 0-token haystack baseline verifying 3/3 (100%) retrieval without distraction.
  - Grid: 7 context lengths [2K, 4K, 8K, 16K, 24K, 32K, 38K] x 5 depths [10%, 30%, 50%, 70%, 90%]
    x 3 needles = 105 long-context evaluations (+ 3 control = 108 total).
"""
from __future__ import annotations

import gc
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/tmp/bilge_niah_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensure transformers>=5 & pyarrow
pkgs = []
try:
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        pkgs.append("transformers>=5.0.0")
except ImportError:
    pkgs.append("transformers>=5.0.0")
for mod, pkg in [("accelerate", "accelerate>=1.0.0"), ("pyarrow", "pyarrow")]:
    try:
        __import__(mod)
    except ImportError:
        pkgs.append(pkg)
if pkgs:
    uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
    cmd = ["uv", "pip", "install", "--system", "-q", "-U", *pkgs] if uv.returncode == 0 else [sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs]
    subprocess.run(cmd, check=True)

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
LENGTHS = [2048, 4096, 8192, 16384, 24576, 32768, 38912]
DEPTHS = [0.10, 0.30, 0.50, 0.70, 0.90]

NEEDLES = [
    {
        "id": "code_k47",
        "fact": "Kuzey Gözlem İstasyonu K-47'nin yıllık kalibrasyon kodu 839241 olarak kaydedilmiştir.",
        "cue": "Yukarıdaki metne göre Kuzey Gözlem İstasyonu K-47'nin yıllık kalibrasyon kodu:",
        "expected": ["839241"],
    },
    {
        "id": "temp_archive",
        "fact": "Anadolu Botanik Arşivi'ndeki nadir tohum kasasının sıcaklığı tam olarak 4,7 santigrat derecede tutulmaktadır.",
        "cue": "Yukarıdaki metne göre Anadolu Botanik Arşivi'ndeki nadir tohum kasasının sıcaklığı:",
        "expected": ["4,7", "4.7"],
    },
    {
        "id": "engineer_marmara",
        "fact": "Marmara Denizaltı Sensör Hattı'nın sorumlu baş mühendisi Serdar Karaca'dır.",
        "cue": "Yukarıdaki metne göre Marmara Denizaltı Sensör Hattı'nın sorumlu baş mühendisi:",
        "expected": ["serdar karaca"],
    },
]


def load_turkish_haystack(min_chars: int = 450_000) -> list[str]:
    """Fetch clean Turkish Wikipedia articles from BILGEM-AI/BILGE-Wiki-Tr-Plus shard 0."""
    print("[1/3] Fetching Turkish Wikipedia haystack from BILGEM-AI/BILGE-Wiki-Tr-Plus...")
    with urllib.request.urlopen("https://huggingface.co/api/datasets/BILGEM-AI/BILGE-Wiki-Tr-Plus/parquet/default/train", timeout=30) as r:
        pq_url = json.loads(r.read().decode())[0]
    tmp_pq = Path("/tmp/wiki_tr_shard0.parquet")
    if not tmp_pq.exists():
        req = urllib.request.Request(pq_url, headers={"User-Agent": "bilge-niah/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            tmp_pq.write_bytes(resp.read())

    pf = pq.ParquetFile(tmp_pq)
    articles = []
    for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
        for t in batch.column("text").to_pylist():
            if isinstance(t, str) and 2500 <= len(t) <= 15000:
                # Ensure none of our needle keywords accidentally exist in the haystack
                low = t.lower()
                if "839241" not in low and "serdar karaca" not in low and "k-47" not in low and "botanik arşivi" not in low:
                    articles.append(t.strip())
        if len(articles) >= 200:
            break

    rng = random.Random(42)
    rng.shuffle(articles)
    # Collect paragraphs until we exceed min_chars (~100K+ tokens)
    paragraphs = []
    tot = 0
    for art in articles:
        for p in art.split("\n"):
            p = p.strip()
            if len(p) >= 80:
                paragraphs.append(p)
                tot += len(p)
        if tot >= min_chars:
            break
    print(f"  Prepared {len(paragraphs)} clean Turkish paragraphs ({tot:,} chars)")
    return paragraphs


def build_prompt(tokenizer, paragraphs: list[str], target_tokens: int, depth: float, needle: dict) -> tuple[str, int]:
    """Assemble exact-token-budget Turkish haystack with needle inserted at `depth`."""
    cue_text = f"\n\n{needle['cue']}"
    fact_text = f"\n\n{needle['fact']}\n\n"
    overhead_toks = len(tokenizer(fact_text + cue_text, add_special_tokens=True)["input_ids"]) + 16
    haystack_budget = max(0, target_tokens - overhead_toks)

    if haystack_budget == 0:
        prompt = f"{needle['fact']}\n\n{needle['cue']}"
        n_toks = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        return prompt, n_toks

    before_budget = int(haystack_budget * depth)
    after_budget = haystack_budget - before_budget

    before_parts = []
    before_toks = 0
    idx = 0
    while idx < len(paragraphs) and before_toks < before_budget:
        p = paragraphs[idx]
        p_toks = len(tokenizer(p + "\n\n", add_special_tokens=False)["input_ids"])
        if before_toks + p_toks > before_budget and before_parts:
            break
        before_parts.append(p)
        before_toks += p_toks
        idx += 1

    after_parts = []
    after_toks = 0
    while idx < len(paragraphs) and after_toks < after_budget:
        p = paragraphs[idx]
        p_toks = len(tokenizer(p + "\n\n", add_special_tokens=False)["input_ids"])
        if after_toks + p_toks > after_budget and after_parts:
            break
        after_parts.append(p)
        after_toks += p_toks
        idx += 1

    prompt = "\n\n".join(before_parts) + fact_text + "\n\n".join(after_parts) + cue_text
    n_toks = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    return prompt, n_toks


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB VRAM) | torch={torch.__version__} | transformers={transformers.__version__}")

    paragraphs = load_turkish_haystack()

    print(f"[2/3] Loading {MODEL_ID} in BF16 (SDPA)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    max_pos = int(getattr(model.config, "max_position_embeddings", 40960))
    print(f"  Loaded! max_position_embeddings={max_pos}")

    def eval_one(prompt: str, expected_list: list[str]) -> dict:
        torch.cuda.reset_peak_memory_stats()
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = int(inputs["input_ids"].shape[1])
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=24,
                do_sample=False,
                temperature=None,
                top_p=None,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        dt = round(time.time() - t0, 2)
        gen_ids = out[0][in_len:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        gen_low = gen_text.lower()
        passed = any(exp in gen_low for exp in expected_list)
        del inputs, out
        torch.cuda.empty_cache()
        return {
            "input_tokens": in_len,
            "passed": passed,
            "generation": gen_text,
            "seconds": dt,
            "peak_vram_gb": peak_gb,
        }

    records = []

    # 0K Control baseline
    print("\n[3/3] Running 0K control baseline...")
    ctrl_pass = 0
    for needle in NEEDLES:
        prompt, _ = build_prompt(tokenizer, paragraphs, 0, 0.5, needle)
        r = eval_one(prompt, needle["expected"])
        r.update({"target_len": 0, "depth": 0.0, "needle_id": needle["id"]})
        records.append(r)
        ctrl_pass += int(r["passed"])
        print(f"  [0K control] {needle['id']}: pass={r['passed']} | gen={r['generation']!r}")
    print(f"  Control accuracy: {ctrl_pass}/{len(NEEDLES)}")

    # Full grid: 2K -> 38K x 5 depths x 3 needles
    length_summary = {}
    for target_len in LENGTHS:
        if target_len >= max_pos - 64:
            continue
        passed_n = 0
        total_n = 0
        oom_hit = False
        depth_scores = {}
        latencies = []
        peak_vrams = []

        for depth in DEPTHS:
            d_pass = 0
            for needle in NEEDLES:
                prompt, _ = build_prompt(tokenizer, paragraphs, target_len, depth, needle)
                try:
                    r = eval_one(prompt, needle["expected"])
                except torch.cuda.OutOfMemoryError:
                    oom_hit = True
                    gc.collect()
                    torch.cuda.empty_cache()
                    r = {
                        "input_tokens": target_len,
                        "passed": False,
                        "generation": "OOM",
                        "seconds": 0.0,
                        "peak_vram_gb": vram_gb,
                        "oom": True,
                    }
                r.update({"target_len": target_len, "depth": depth, "needle_id": needle["id"]})
                records.append(r)
                if not r.get("oom"):
                    d_pass += int(r["passed"])
                    passed_n += int(r["passed"])
                    total_n += 1
                    latencies.append(r["seconds"])
                    peak_vrams.append(r["peak_vram_gb"])
            depth_scores[f"{int(depth*100)}%"] = f"{d_pass}/{len(NEEDLES)}"
            if oom_hit:
                break

        acc = round(passed_n / max(1, total_n) * 100, 1) if total_n else 0.0
        length_summary[str(target_len)] = {
            "passed": passed_n,
            "total": total_n,
            "accuracy_pct": acc,
            "by_depth": depth_scores,
            "mean_seconds": round(sum(latencies) / max(1, len(latencies)), 2) if latencies else None,
            "max_peak_vram_gb": max(peak_vrams) if peak_vrams else None,
            "oom": oom_hit,
        }
        print(
            f"  [len={target_len:>5}] acc={acc:5.1f}% ({passed_n}/{total_n}) | "
            f"depths={depth_scores} | avg_s={length_summary[str(target_len)]['mean_seconds']} | "
            f"peak_vram={length_summary[str(target_len)]['max_peak_vram_gb']} GB | oom={oom_hit}",
            flush=True,
        )
        # Incremental save
        summary_out = {
            "model": MODEL_ID,
            "hardware": {"gpu": gpu_name, "vram_gb": vram_gb, "dtype": "bfloat16", "attn": "sdpa"},
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "max_position_embeddings": max_pos,
            "control_0k": {"passed": ctrl_pass, "total": len(NEEDLES)},
            "by_length": length_summary,
            "records": records,
        }
        (OUT_DIR / "niah_results.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
        if oom_hit:
            print(f"  Stopping grid early due to OOM at {target_len} tokens.")
            break

    print("\n=== DONE! Saved ->", OUT_DIR / "niah_results.json")


if __name__ == "__main__":
    main()
