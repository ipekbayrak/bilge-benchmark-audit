#!/usr/bin/env python3
"""
Collect per-question GSM8K-TR (5-shot, repetition_penalty=1.0, log_samples=True)
outputs for kanklc/KanKilic-9B-GPTQ-w4w8-hizli under the exact EleutherAI PR #5005
protocol (`bilge_gsm8k_tr`, BF16 activations).

Loads mixed 4/8-bit `compressed-tensors` weights on CPU, decompresses both bit-width
groups (group_0 8-bit + group_1 4-bit) cleanly with `ModelCompressor.decompress_model`,
transfers the exact decompressed BF16 weights into a vanilla `Qwen3ForCausalLM`
(avoiding A100 sm_80 compressed-tensors CUDA kernel issues and running at full cuBLAS
BF16 speed), and uploads compact per-question JSONL + summary JSON to
`ipekbayrak/bilge-eval-artifacts`.
"""
from __future__ import annotations

import copy
import gc
import gzip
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


def load_decompressed_clean_model(model_id: str, dtype):
    import torch
    from compressed_tensors.compressors import ModelCompressor
    from transformers import AutoConfig, AutoModelForCausalLM, CompressedTensorsConfig

    print(f"Loading compressed-tensors checkpoint on CPU: {model_id}", flush=True)
    qmodel = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cpu")

    q_proj = qmodel.model.layers[0].self_attn.q_proj
    if hasattr(q_proj, "weight_packed"):
        print("Decompressing mixed 4/8-bit weights on CPU via ModelCompressor...", flush=True)
        if getattr(qmodel, "hf_quantizer", None) is not None and getattr(qmodel.hf_quantizer, "compressor", None) is not None:
            comp = qmodel.hf_quantizer.compressor
        else:
            raw_cfg = AutoConfig.from_pretrained(model_id)
            qcfg = CompressedTensorsConfig.from_dict(dict(raw_cfg.quantization_config))
            qcfg.post_init()
            comp = ModelCompressor.from_compression_config(qcfg)
        comp.decompress_model(qmodel)
    else:
        print("Weights already decompressed during load.", flush=True)

    assert hasattr(qmodel.model.layers[0].self_attn.q_proj, "weight"), "Decompression did not materialize weight!"
    assert hasattr(qmodel.model.layers[0].self_attn.o_proj, "weight"), "4-bit o_proj weight missing!"

    clean_cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(clean_cfg, "quantization_config"):
        delattr(clean_cfg, "quantization_config")
    clean_model = AutoModelForCausalLM.from_config(clean_cfg, dtype=dtype)
    expected_keys = set(clean_model.state_dict().keys())

    # Transfer exact decompressed tensors into vanilla Qwen3ForCausalLM (zero compressed-tensors hooks)
    q_sd = qmodel.state_dict()
    clean_sd = {k: q_sd[k].to(dtype) for k in expected_keys}
    clean_model.load_state_dict(clean_sd, strict=True, assign=True)
    if getattr(qmodel, "generation_config", None) is not None:
        clean_model.generation_config = copy.deepcopy(qmodel.generation_config)

    del q_sd, clean_sd, qmodel
    gc.collect()

    clean_model = clean_model.to("cuda:0")
    clean_model.eval()
    return clean_model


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
    from transformers import AutoTokenizer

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

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_decompressed_clean_model(MODEL_ID, torch.bfloat16)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.repetition_penalty = 1.0
        model.generation_config.do_sample = False
        for k in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, k):
                setattr(model.generation_config, k, None)

    q_proj = model.model.layers[0].self_attn.q_proj
    o_proj = model.model.layers[0].self_attn.o_proj
    mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(
        f"Clean decompressed model on CUDA: {mem_gb} GB VRAM | "
        f"q_proj={type(q_proj).__name__}({q_proj.weight.dtype}, finite={bool(torch.isfinite(q_proj.weight).all())}) | "
        f"o_proj={type(o_proj).__name__}({o_proj.weight.dtype}, finite={bool(torch.isfinite(o_proj.weight).all())})",
        flush=True,
    )

    # 1-second CUDA smoke test before launching the full 1,319-question evaluation
    test_inp = tokenizer("Soru: Ali'nin 3 elması var, 4 elma daha aldı. Toplam kaç elması oldu?\nCevap:", return_tensors="pt").to(model.device)
    with torch.inference_mode():
        test_out = model.generate(**test_inp, max_new_tokens=24, do_sample=False, repetition_penalty=1.0)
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
        "load_mode": "CPU ModelCompressor.decompress_model -> vanilla Qwen3ForCausalLM (BF16)",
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
