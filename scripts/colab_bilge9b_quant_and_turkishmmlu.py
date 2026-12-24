#!/usr/bin/env python3
"""
Two controlled Turkish evaluations on Colab GPU:
  Part 1: Native Turkish curriculum benchmark (AYueksel/TurkishMMLU, 900 test questions across
          9 Turkish high-school/university subjects, 0-shot AND 5-shot using official dev split)
          comparing BILGEM-AI/Bilge-9B-base vs Qwen/Qwen3-8B-Base vs zai-org/glm-4-9b-hf in BF16.
  Part 2: Quantization impact on BILGEM-AI/Bilge-9B-base (8-bit LLM.int8, 4-bit NF4, and
          community GPTQ w4w8 kanklc/KanKilic-9B-GPTQ-w4w8-hizli) across ALL 5 official Turkish
          lm-evaluation-harness tasks (5,883 questions; ARC Cloze, ARC MC, Hellaswag-TR, PIQA-TR
          0-shot + GSM8K-TR 5-shot with repetition_penalty=1.0), apples-to-apples against BF16.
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
RUN_TURKISHMMLU = os.environ.get("RUN_TURKISHMMLU", "1") == "1"
RUN_QUANT = os.environ.get("RUN_QUANT", "1") == "1"

SUBJECTS = [
    "Biology",
    "Chemistry",
    "Geography",
    "History",
    "Mathematics",
    "Philosophy",
    "Physics",
    "Religion and Ethics",
    "Turkish Language and Literature",
]
SUBJECT_TR = {
    "Biology": "Biyoloji",
    "Chemistry": "Kimya",
    "Geography": "Coğrafya",
    "History": "Tarih",
    "Mathematics": "Matematik",
    "Philosophy": "Felsefe",
    "Physics": "Fizik",
    "Religion and Ethics": "Din Kültürü ve Ahlak Bilgisi",
    "Turkish Language and Literature": "Türk Dili ve Edebiyatı",
}
LETTERS = ["A", "B", "C", "D", "E"]


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("lm_eval", "lm-eval>=0.4.8"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("bitsandbytes", "bitsandbytes>=0.45.0"),
        ("compressed_tensors", "compressed-tensors"),
    ]:
        try:
            m = __import__(mod)
            if mod == "transformers" and int(m.__version__.split(".")[0]) < 5:
                need.append(pkg)
        except ImportError:
            need.append(pkg)
    if need:
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        cmd = (
            ["uv", "pip", "install", "--system", "-q", "-U", *need]
            if uv.returncode == 0
            else [sys.executable, "-m", "pip", "install", "-q", "-U", *need]
        )
        print("Installing packages:", need, flush=True)
        subprocess.run(cmd, check=True)


def setup_hf_token() -> None:
    if not os.environ.get("HF_TOKEN"):
        try:
            from google.colab import userdata  # type: ignore

            tok = userdata.get("HF_TOKEN")
            if tok:
                os.environ["HF_TOKEN"] = tok
        except Exception:
            pass
    if os.environ.get("HF_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]


def format_mmlu_item(row: dict, include_answer: bool = False) -> str:
    lines = [f"Soru: {row['question']}"]
    for letter, choice in zip(LETTERS, row["choices"]):
        lines.append(f"{letter}) {choice}")
    if include_answer:
        lines.append(f"Cevap: {row['answer']}")
    else:
        lines.append("Cevap:")
    return "\n".join(lines)


def load_turkishmmlu() -> dict[str, dict[str, list[dict]]]:
    from huggingface_hub import hf_hub_download

    data = {}
    for subj in SUBJECTS:
        dev_p = hf_hub_download(
            repo_id="AYueksel/TurkishMMLU",
            filename=f"dev/TurkishMMLU_{subj}.json",
            repo_type="dataset",
        )
        test_p = hf_hub_download(
            repo_id="AYueksel/TurkishMMLU",
            filename=f"test/TurkishMMLU_{subj}.json",
            repo_type="dataset",
        )
        data[subj] = {
            "dev": json.loads(Path(dev_p).read_text(encoding="utf-8")),
            "test": json.loads(Path(test_p).read_text(encoding="utf-8")),
        }
    return data


def eval_turkishmmlu_model(model_id: str, data: dict) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n[TurkishMMLU] Loading {model_id} (BF16) ...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    # Check if " A" .. " E" are single tokens
    choice_ids = [tokenizer.encode(f" {L}", add_special_tokens=False) for L in LETTERS]
    single_token_ok = all(len(ids) == 1 for ids in choice_ids)
    choice_token_ids = [ids[0] for ids in choice_ids] if single_token_ok else None
    print(
        f"[TurkishMMLU] {model_id} choice token IDs (' A'..' E'): {choice_ids} | single_tok={single_token_ok}",
        flush=True,
    )

    out = {"model": model_id, "dtype": "bfloat16", "single_token_choices": single_token_ok}

    for n_shot in (0, 5):
        t_shot = time.time()
        subj_scores = {}
        tot_correct = 0
        tot_n = 0
        for subj in SUBJECTS:
            header = f"Aşağıdaki {SUBJECT_TR[subj]} çoktan seçmeli sorusunu doğru şıkkı (A, B, C, D veya E) vererek cevaplayın.\n\n"
            prefix = header
            if n_shot > 0:
                dev_rows = data[subj]["dev"][:n_shot]
                prefix += "\n\n".join(format_mmlu_item(r, include_answer=True) for r in dev_rows) + "\n\n"

            test_rows = data[subj]["test"]
            prompts = [prefix + format_mmlu_item(r, include_answer=False) for r in test_rows]
            golds = [r["answer"].strip().upper() for r in test_rows]

            correct = 0
            bs = 4 if n_shot == 5 else 8
            start = 0
            while start < len(prompts):
                batch_p = prompts[start : start + bs]
                batch_g = golds[start : start + bs]
                try:
                    if single_token_ok:
                        enc = tokenizer(
                            batch_p,
                            padding=True,
                            truncation=True,
                            max_length=4096,
                            return_tensors="pt",
                        ).to(model.device)
                        with torch.inference_mode():
                            logits = model(**enc).logits[:, -1, :]
                            log_probs = F.log_softmax(logits.float(), dim=-1)
                            c_scores = log_probs[:, choice_token_ids]
                            preds = c_scores.argmax(dim=-1).tolist()
                        for p_idx, g in zip(preds, batch_g):
                            if LETTERS[p_idx] == g:
                                correct += 1
                    else:
                        # Exact multi-token conditional log-likelihood fallback
                        for p_txt, g in zip(batch_p, batch_g):
                            p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
                            best_l = None
                            best_s = -1e18
                            for L, c_ids in zip(LETTERS, choice_ids):
                                full = torch.tensor([p_ids + c_ids], device=model.device)
                                with torch.inference_mode():
                                    lg = model(full).logits[0]
                                lp = F.log_softmax(lg.float(), dim=-1)
                                s = sum(
                                    float(lp[len(p_ids) - 1 + j, tok_id])
                                    for j, tok_id in enumerate(c_ids)
                                )
                                if s > best_s:
                                    best_s = s
                                    best_l = L
                            if best_l == g:
                                correct += 1
                    start += len(batch_p)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs <= 1:
                        raise
                    bs = max(1, bs // 2)
                    print(f"[TurkishMMLU] OOM -> lowering bs to {bs}", flush=True)
            subj_scores[subj] = {
                "correct": correct,
                "total": len(test_rows),
                "acc_pct": round(100.0 * correct / len(test_rows), 2),
            }
            tot_correct += correct
            tot_n += len(test_rows)

        out[f"{n_shot}shot"] = {
            "overall_correct": tot_correct,
            "overall_total": tot_n,
            "overall_acc_pct": round(100.0 * tot_correct / tot_n, 2),
            "elapsed_s": round(time.time() - t_shot, 1),
            "by_subject": subj_scores,
        }
        print(
            f"[TurkishMMLU] {model_id} {n_shot}-shot: {tot_correct}/{tot_n} ({out[f'{n_shot}shot']['overall_acc_pct']}%)",
            flush=True,
        )

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def ensure_pr5005_tasks() -> Path:
    repo_dir = Path("/tmp/bilge_lm_eval_pr5005")
    task_dir = repo_dir / "lm_eval" / "tasks" / "bilge_tr"
    if task_dir.exists():
        return task_dir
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


def run_quant_suite(task_dir: Path) -> dict:
    configs = [
        {
            "key": "bilge9b_int8",
            "label": "Bilge-9B-base (bitsandbytes 8-bit LLM.int8)",
            "model_args": "pretrained=BILGEM-AI/Bilge-9B-base,load_in_8bit=True,dtype=bfloat16",
            "mc_batch": "auto",
            "gsm_batch": "16",
        },
        {
            "key": "bilge9b_nf4",
            "label": "Bilge-9B-base (bitsandbytes 4-bit NF4 double-quant)",
            "model_args": "pretrained=BILGEM-AI/Bilge-9B-base,load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=bfloat16",
            "mc_batch": "auto",
            "gsm_batch": "16",
        },
        {
            "key": "bilge9b_gptq_w4w8",
            "label": "kanklc/KanKilic-9B-GPTQ-w4w8-hizli (compressed-tensors w4/w8)",
            "model_args": "pretrained=kanklc/KanKilic-9B-GPTQ-w4w8-hizli,dtype=bfloat16",
            "mc_batch": "16",
            "gsm_batch": "16",
        },
    ]

    all_res = {}
    cache_path = OUT_DIR / "bilge9b_quant_results.json"
    if cache_path.exists():
        all_res = json.loads(cache_path.read_text(encoding="utf-8"))

    for cfg in configs:
        key = cfg["key"]
        if key in all_res and all_res[key].get("status") == "ok":
            print(f"[QUANT] Skipping completed {key}", flush=True)
            continue

        entry = {"label": cfg["label"], "model_args": cfg["model_args"], "results": {}}
        try:
            t0 = time.time()
            mc_out = OUT_DIR / f"{key}_mc"
            print(f"\n[QUANT] Running {key} MC 0-shot ...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lm_eval",
                    "--model",
                    "hf",
                    "--model_args",
                    cfg["model_args"],
                    "--include_path",
                    str(task_dir),
                    "--tasks",
                    "bilge_arc_challenge_tr,bilge_arc_challenge_tr_mc,bilge_hellaswag_tr,bilge_piqa_tr",
                    "--num_fewshot",
                    "0",
                    "--batch_size",
                    cfg["mc_batch"],
                    "--output_path",
                    str(mc_out),
                ],
                check=True,
            )
            entry["mc_elapsed_s"] = round(time.time() - t0, 1)
            for rf in sorted(mc_out.rglob("results_*.json")):
                entry["results"].update(json.loads(rf.read_text()).get("results", {}))

            t1 = time.time()
            gsm_out = OUT_DIR / f"{key}_gsm8k"
            print(f"\n[QUANT] Running {key} GSM8K-TR 5-shot (rp=1.0) ...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lm_eval",
                    "--model",
                    "hf",
                    "--model_args",
                    cfg["model_args"],
                    "--include_path",
                    str(task_dir),
                    "--tasks",
                    "bilge_gsm8k_tr",
                    "--num_fewshot",
                    "5",
                    "--batch_size",
                    cfg["gsm_batch"],
                    "--gen_kwargs",
                    "repetition_penalty=1.0",
                    "--output_path",
                    str(gsm_out),
                ],
                check=True,
            )
            entry["gsm8k_elapsed_s"] = round(time.time() - t1, 1)
            for rf in sorted(gsm_out.rglob("results_*.json")):
                entry["results"].update(json.loads(rf.read_text()).get("results", {}))
            entry["status"] = "ok"
        except Exception as e:
            entry["status"] = "error"
            entry["error"] = str(e)
            print(f"[QUANT] {key} failed: {e}", flush=True)

        all_res[key] = entry
        cache_path.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")

    return all_res


def main() -> None:
    ensure_packages()
    setup_hf_token()

    import torch
    import transformers
    import lm_eval

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"GPU: {gpu_name} ({vram_gb} GB) | transformers={transformers.__version__} | lm_eval={lm_eval.__version__}",
        flush=True,
    )

    if RUN_TURKISHMMLU:
        data = load_turkishmmlu()
        mmlu_path = OUT_DIR / "turkishmmlu_bf16_3models.json"
        mmlu_out = {
            "dataset": "AYueksel/TurkishMMLU",
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "models": {},
        }
        if mmlu_path.exists():
            mmlu_out = json.loads(mmlu_path.read_text(encoding="utf-8"))
        for mid in [
            "BILGEM-AI/Bilge-9B-base",
            "Qwen/Qwen3-8B-Base",
            "zai-org/glm-4-9b-hf",
        ]:
            if mid in mmlu_out["models"]:
                print(f"[TurkishMMLU] Reusing cached {mid}", flush=True)
                continue
            mmlu_out["models"][mid] = eval_turkishmmlu_model(mid, data)
            mmlu_path.write_text(json.dumps(mmlu_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== TURKISHMMLU SUMMARY ===", flush=True)
        for mid, mres in mmlu_out["models"].items():
            print(
                f"  {mid:28s} | 0-shot: {mres['0shot']['overall_acc_pct']:5.2f}% | 5-shot: {mres['5shot']['overall_acc_pct']:5.2f}%",
                flush=True,
            )

    if RUN_QUANT:
        task_dir = ensure_pr5005_tasks()
        qres = run_quant_suite(task_dir)
        print("\n=== BILGE-9B QUANT SUMMARY ===", flush=True)
        print(json.dumps(qres, ensure_ascii=False, indent=2), flush=True)

    tok = os.environ.get("HF_TOKEN")
    if tok:
        try:
            import tarfile
            from huggingface_hub import HfApi

            tar_path = OUT_DIR / "bilge9b_quant_turkishmmlu_results.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tar:
                for p in OUT_DIR.glob("*.json"):
                    tar.add(p, arcname=p.name)
            api = HfApi(token=tok)
            api.create_repo(
                repo_id="ipekbayrak/bilge-eval-artifacts",
                repo_type="dataset",
                private=True,
                exist_ok=True,
            )
            api.upload_file(
                path_or_fileobj=str(tar_path),
                path_in_repo="bilge9b_quant_turkishmmlu_results.tar.gz",
                repo_id="ipekbayrak/bilge-eval-artifacts",
                repo_type="dataset",
            )
            print("Uploaded bilge9b_quant_turkishmmlu_results.tar.gz to private HF dataset", flush=True)
        except Exception as e:
            print(f"Artifact upload warning: {e}", flush=True)


if __name__ == "__main__":
    main()
