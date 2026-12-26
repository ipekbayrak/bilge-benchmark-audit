#!/usr/bin/env python3
"""
Collect per-question GSM8K-TR (5-shot, repetition_penalty=1.0, log_samples=True)
outputs for kanklc/KanKilic-9B-GPTQ-w4w8-hizli under the exact EleutherAI PR #5005
protocol (`bilge_gsm8k_tr`, BF16 activations, HF transformers + compressed-tensors).

Uploads compact per-question JSONL + summary JSON to `ipekbayrak/bilge-eval-artifacts`.
"""
from __future__ import annotations

import gc
import gzip
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_kankilic_gsm8k"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")
MODEL_ID = "kanklc/KanKilic-9B-GPTQ-w4w8-hizli"


def ensure_packages() -> None:
    checks = [
        ("lm_eval", "lm-eval"),
        ("compressed_tensors", "compressed-tensors"),
        ("accelerate", "accelerate"),
        ("datasets", "datasets"),
        ("huggingface_hub", "huggingface_hub"),
    ]
    missing = []
    for mod, pkg in checks:
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        cmd = (
            ["uv", "pip", "install", "--system", "-q", *missing]
            if uv.returncode == 0
            else [sys.executable, "-m", "pip", "install", "-q", *missing]
        )
        print("Installing packages:", missing, flush=True)
        subprocess.run(cmd, check=True)

    # Ensure transformers has CompressedTensorsConfig(dequantize=True) (>=5.27.0) without touching torch
    import transformers
    from transformers import CompressedTensorsConfig

    if "dequantize" not in inspect.signature(CompressedTensorsConfig.__init__).parameters:
        print(f"Upgrading transformers from {transformers.__version__} for dequantize=True support...", flush=True)
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        cmd = (
            ["uv", "pip", "install", "--system", "-q", "--no-deps", "transformers>=5.27.1"]
            if uv.returncode == 0
            else [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "transformers>=5.27.1"]
        )
        subprocess.run(cmd, check=True)
        os.execv(sys.executable, [sys.executable, *sys.argv])


def setup_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from google.colab import userdata  # type: ignore

            tok = userdata.get("HF_TOKEN")
            if tok:
                os.environ["HF_TOKEN"] = tok
        except Exception:
            pass
    if tok:
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    return tok


def ensure_pr5005_tasks() -> Path:
    repo_dir = Path("/tmp/bilge_lm_eval_pr5005")
    task_dir = repo_dir / "lm_eval" / "tasks" / "bilge_tr"
    if not task_dir.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "add-bilge-tr-benchmarks",
                "https://github.com/ipekbayrak/lm-evaluation-harness.git",
                str(repo_dir),
            ],
            check=True,
        )
    return task_dir


def upload_file_hf(path: Path, remote_name: str, tok: str | None) -> None:
    if not tok:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(repo_id=ARTIFACT_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=remote_name,
        repo_id=ARTIFACT_REPO,
        repo_type="dataset",
    )
    print(f"Uploaded {remote_name} ({path.stat().st_size} bytes) to {ARTIFACT_REPO}", flush=True)


def extract_first_resp(val) -> str:
    if isinstance(val, list) and val:
        inner = val[0]
        if isinstance(inner, list) and inner:
            return str(inner[0])
        return str(inner)
    return str(val)


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()
    task_dir = ensure_pr5005_tasks()

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, CompressedTensorsConfig

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    sha = HfApi(token=tok).model_info(MODEL_ID).sha
    gsm_bs = 32 if vram_gb >= 38 else 4
    print(
        f"GPU: {gpu_name} ({vram_gb} GB) | tf={transformers.__version__} | lm_eval={lm_eval.__version__} | bs={gsm_bs} | sha={sha}",
        flush=True,
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = AutoConfig.from_pretrained(MODEL_ID)
    qdict = (
        dict(cfg.quantization_config)
        if isinstance(cfg.quantization_config, dict)
        else cfg.quantization_config.to_dict()
    )
    qdict["dequantize"] = True
    qcfg = CompressedTensorsConfig.from_dict(qdict)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=qcfg,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.repetition_penalty = 1.0
        model.generation_config.do_sample = False
        for k in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, k):
                setattr(model.generation_config, k, None)

    q_proj = model.model.layers[0].self_attn.q_proj
    mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(
        f"Loaded {MODEL_ID} (dequantize=True): {mem_gb} GB VRAM | q_proj={type(q_proj).__name__} ({q_proj.weight.dtype})",
        flush=True,
    )

    # 1-second CUDA smoke test before launching the full 1,319-question evaluation
    test_inp = tokenizer("Soru: 2 + 2 kaçtır?\nCevap:", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        test_out = model.generate(**test_inp, max_new_tokens=16, do_sample=False, repetition_penalty=1.0)
    torch.cuda.synchronize()
    print("Smoke test OK:", repr(tokenizer.decode(test_out[0], skip_special_tokens=True)), flush=True)

    tm = TaskManager(include_path=str(task_dir))
    lm_g = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=gsm_bs, device="cuda:0")

    t0 = time.time()
    res = lm_eval.simple_evaluate(
        model=lm_g,
        tasks=["bilge_gsm8k_tr"],
        num_fewshot=5,
        gen_kwargs={"repetition_penalty": 1.0},
        log_samples=True,
        task_manager=tm,
    )
    elapsed_s = round(time.time() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    raw_samples = res["samples"]["bilge_gsm8k_tr"]
    by_doc: dict[int, dict] = {}
    for s in raw_samples:
        did = int(s["doc_id"])
        rec = by_doc.setdefault(
            did,
            {
                "doc_id": did,
                "doc_hash": s.get("doc_hash"),
                "prompt_hash": s.get("prompt_hash"),
                "target_hash": s.get("target_hash"),
                "gold_answer": str(s["doc"].get("gold_answer", "")),
                "response": extract_first_resp(s.get("resps")),
            },
        )
        flt = s.get("filter")
        f_pred = extract_first_resp(s.get("filtered_resps"))
        em = float(s.get("exact_match", 0.0))
        if flt == "strict-match":
            rec["strict_match"] = em
            rec["strict_pred"] = f_pred
        elif flt == "flexible-extract":
            rec["flexible_extract"] = em
            rec["flexible_pred"] = f_pred

    ordered = [by_doc[i] for i in sorted(by_doc)]
    samples_gz = OUT_DIR / "kankilic_gptq_w4w8_gsm8k_samples.jsonl.gz"
    with gzip.open(samples_gz, "wt", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "model": MODEL_ID,
        "sha": sha,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": "bfloat16",
        "load_mode": "CompressedTensorsConfig(dequantize=True)",
        "batch_size": gsm_bs,
        "transformers_version": transformers.__version__,
        "lm_eval_version": lm_eval.__version__,
        "model_mem_gb": mem_gb,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": elapsed_s,
        "n_samples": len(ordered),
        "results": res["results"]["bilge_gsm8k_tr"],
    }
    summary_path = OUT_DIR / "kankilic_gptq_w4w8_gsm8k_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    upload_file_hf(samples_gz, "kankilic_gptq_w4w8_gsm8k_samples.jsonl.gz", tok)
    upload_file_hf(summary_path, "kankilic_gptq_w4w8_gsm8k_summary.json", tok)

    r = summary["results"]
    print("\n=== KANKILIC GPTQ GSM8K-TR SAMPLES SUMMARY ===", flush=True)
    print(
        f"n={len(ordered)} | strict={r['exact_match,strict-match']*100:.2f}% (±{r['exact_match_stderr,strict-match']*100:.2f}) | "
        f"flex={r['exact_match,flexible-extract']*100:.2f}% (±{r['exact_match_stderr,flexible-extract']*100:.2f}) | "
        f"elapsed={elapsed_s}s | peak_vram={peak_vram_gb}GB",
        flush=True,
    )

    del lm_g, model
    gc.collect()
    torch.cuda.empty_cache()
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hub.exists():
        for p in hub.glob("models--*"):
            shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    main()
