#!/usr/bin/env python3
"""
Controlled Bilge-9B-base quantization evaluation (transformers>=5 compatible via
explicit BitsAndBytesConfig + lm_eval.models.huggingface.HFLM(pretrained=model)).

Evaluates on the exact EleutherAI PR #5005 bilge_tr tasks:
  - bilge9b_int8: BILGEM-AI/Bilge-9B-base (bitsandbytes 8-bit LLM.int8)
  - bilge9b_nf4:  BILGEM-AI/Bilge-9B-base (bitsandbytes 4-bit NF4 double-quant, bf16 compute)
  - bilge9b_gptq_w4w8: kanklc/KanKilic-9B-GPTQ-w4w8-hizli (compressed-tensors w4/w8; reuses cached MC if present)
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_bilge9b"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge9b_quant_complete.json"
PREV_JSON = OUT_DIR / "bilge9b_quant_results.json"

MC_TASKS = [
    "bilge_arc_challenge_tr",
    "bilge_arc_challenge_tr_mc",
    "bilge_hellaswag_tr",
    "bilge_piqa_tr",
]
GSM_TASKS = ["bilge_gsm8k_tr"]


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


def upload_json(path: Path, remote_name: str, tok: str | None) -> None:
    if not tok:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(
            repo_id="ipekbayrak/bilge-eval-artifacts",
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=remote_name,
            repo_id="ipekbayrak/bilge-eval-artifacts",
            repo_type="dataset",
        )
        print(f"Uploaded {remote_name} to private HF dataset", flush=True)
    except Exception as e:
        print(f"Upload warning: {e}", flush=True)


def load_variant(key: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if key == "bilge9b_int8":
        model_id = "BILGEM-AI/Bilge-9B-base"
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=qcfg, device_map="auto"
        )
    elif key == "bilge9b_nf4":
        model_id = "BILGEM-AI/Bilge-9B-base"
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=qcfg, device_map="auto"
        )
    elif key == "bilge9b_gptq_w4w8":
        model_id = "kanklc/KanKilic-9B-GPTQ-w4w8-hizli"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        )
    else:
        raise ValueError(key)

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.repetition_penalty = 1.0
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    return model, tokenizer, mem_gb


def main() -> None:
    tok = setup_hf_token()
    task_dir = ensure_pr5005_tasks()

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    import torch
    import transformers

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"GPU: {gpu_name} ({vram_gb} GB) | transformers={transformers.__version__} | lm_eval={lm_eval.__version__}",
        flush=True,
    )

    tm = TaskManager(include_path=str(task_dir))

    data = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "transformers_version": transformers.__version__,
        "lm_eval_version": lm_eval.__version__,
        "variants": {},
    }
    if OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # Seed GPTQ MC results from previous run if available
    if PREV_JSON.exists() and "bilge9b_gptq_w4w8" not in data["variants"]:
        prev = json.loads(PREV_JSON.read_text(encoding="utf-8"))
        gptq_prev = prev.get("bilge9b_gptq_w4w8", {})
        if all(t in gptq_prev.get("results", {}) for t in MC_TASKS):
            data["variants"]["bilge9b_gptq_w4w8"] = {
                "label": gptq_prev["label"],
                "results": dict(gptq_prev["results"]),
                "mc_elapsed_s": gptq_prev.get("mc_elapsed_s"),
                "status": "partial_mc_cached",
            }
            print("Seeded cached GPTQ MC results (4/4 tasks)", flush=True)

    order = [
        ("bilge9b_int8", "Bilge-9B-base (bitsandbytes 8-bit LLM.int8)"),
        ("bilge9b_nf4", "Bilge-9B-base (bitsandbytes 4-bit NF4 double-quant)"),
        ("bilge9b_gptq_w4w8", "kanklc/KanKilic-9B-GPTQ-w4w8-hizli (compressed-tensors w4/w8)"),
    ]

    for key, label in order:
        entry = data["variants"].setdefault(key, {"label": label, "results": {}})
        need_mc = not all(t in entry["results"] for t in MC_TASKS)
        need_gsm = "bilge_gsm8k_tr" not in entry["results"]
        if not need_mc and not need_gsm and entry.get("model_mem_gb"):
            print(f"[{key}] Already complete, skipping", flush=True)
            continue

        print(f"\n=== [{key}] Loading {label} ===", flush=True)
        model, tokenizer, mem_gb = load_variant(key)
        entry["model_mem_gb"] = mem_gb
        print(f"[{key}] Loaded model GPU memory: {mem_gb} GB", flush=True)

        try:
            if need_mc:
                t0 = time.time()
                print(f"[{key}] Running 4 MC tasks (0-shot, batch_size=8) ...", flush=True)
                lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, device="cuda:0")
                res_mc = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=MC_TASKS,
                    num_fewshot=0,
                    log_samples=False,
                    task_manager=tm,
                )
                entry["results"].update(res_mc["results"])
                entry["mc_elapsed_s"] = round(time.time() - t0, 1)
                entry["mc_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                upload_json(OUT_JSON, "bilge9b_quant_complete.json", tok)
                del lm
                gc.collect()
                torch.cuda.empty_cache()

            if need_gsm:
                t1 = time.time()
                gsm_bs = 8
                print(f"[{key}] Running bilge_gsm8k_tr (5-shot, rp=1.0, batch_size={gsm_bs}) ...", flush=True)
                lm_g = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=gsm_bs, device="cuda:0")
                res_g = lm_eval.simple_evaluate(
                    model=lm_g,
                    tasks=GSM_TASKS,
                    num_fewshot=5,
                    gen_kwargs={"repetition_penalty": 1.0},
                    log_samples=False,
                    task_manager=tm,
                )
                entry["results"].update(res_g["results"])
                entry["gsm8k_elapsed_s"] = round(time.time() - t1, 1)
                entry["gsm8k_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                del lm_g
            entry["status"] = "ok"
        except Exception as e:
            entry["status"] = "error"
            entry["error"] = str(e)
            print(f"[{key}] ERROR: {e}", flush=True)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge9b_quant_complete.json", tok)

    print("\n=== BILGE-9B QUANT COMPLETE SUMMARY ===", flush=True)
    for key, _ in order:
        v = data["variants"].get(key, {})
        r = v.get("results", {})
        arc_c = r.get("bilge_arc_challenge_tr", {})
        arc_m = r.get("bilge_arc_challenge_tr_mc", {})
        hs = r.get("bilge_hellaswag_tr", {})
        pq = r.get("bilge_piqa_tr", {})
        gsm = r.get("bilge_gsm8k_tr", {})
        print(
            f"{key:18s} | mem={v.get('model_mem_gb')}GB | "
            f"ARC-C={arc_c.get('acc,none', 0)*100:.2f}/{arc_c.get('acc_norm,none', 0)*100:.2f} | "
            f"ARC-MC={arc_m.get('acc,none', 0)*100:.2f} | "
            f"HS={hs.get('acc,none', 0)*100:.2f}/{hs.get('acc_norm,none', 0)*100:.2f} | "
            f"PIQA={pq.get('acc,none', 0)*100:.2f}/{pq.get('acc_norm,none', 0)*100:.2f} | "
            f"GSM8K={gsm.get('exact_match,strict-match', 0)*100:.2f}/{gsm.get('exact_match,flexible-extract', 0)*100:.2f} | "
            f"status={v.get('status')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
