#!/usr/bin/env python3
"""
Controlled BF16 evaluation of top community Bilge-9B-base fine-tunes vs BILGEM-AI/Bilge-9B-base
to measure instruction-tuning gains and catastrophic forgetting under identical protocols:
  - EleutherAI PR #5005 bilge_tr 4 MC tasks (0-shot): ARC-TR Cloze, ARC-TR MC, Hellaswag-TR, PIQA-TR
  - AYueksel/TurkishMMLU (900 test items, 0-shot and 5-shot)
  - bilge_gsm8k_tr (1,319 test items, 5-shot greedy, repetition_penalty=1.0)
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_community"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge9b_community_finetunes_bf16.json"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")

COMMUNITY_MODELS = [
    "merterbak/Kivilcim-Bilge-9B-Instruct-TR",
    "DenizDius/Bilge-9B-Talimat",
    "AlperKTS/KTS-Bilge-9B-Reasoning",
    "AlperKTS/KTS-Bilge-9B-Sohbet",
    "tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2",
]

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
MC_TASKS = [
    "bilge_arc_challenge_tr",
    "bilge_arc_challenge_tr_mc",
    "bilge_hellaswag_tr",
    "bilge_piqa_tr",
]


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("lm_eval", "lm-eval>=0.4.8"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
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


def prune_hf_model_cache() -> None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return
    for p in hub.glob("models--*"):
        shutil.rmtree(p, ignore_errors=True)
    xet = Path.home() / ".cache" / "huggingface" / "xet"
    if xet.exists():
        shutil.rmtree(xet, ignore_errors=True)


def upload_json(path: Path, remote_name: str, tok: str | None) -> None:
    if not tok:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=ARTIFACT_REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=remote_name,
            repo_id=ARTIFACT_REPO,
            repo_type="dataset",
        )
        print(f"Uploaded {remote_name} to {ARTIFACT_REPO}", flush=True)
    except Exception as e:
        print(f"Upload warning: {e}", flush=True)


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


def format_mc_item(question: str, choices: list[str], answer: str | None = None) -> str:
    lines = [f"Soru: {question}"]
    for L, ch in zip(LETTERS[: len(choices)], choices):
        lines.append(f"{L}) {ch}")
    lines.append(f"Cevap: {answer}" if answer is not None else "Cevap:")
    return "\n".join(lines)


def eval_turkishmmlu(model, tokenizer, data: dict) -> dict:
    import torch

    choice_token_ids = [tokenizer.encode(f" {L}", add_special_tokens=False)[0] for L in LETTERS]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    res = {}
    for n_shot in (0, 5):
        tot_c = tot_n = 0
        by_subj = {}
        for subj in SUBJECTS:
            header = f"Aşağıdaki {SUBJECT_TR[subj]} çoktan seçmeli sorusunu doğru şıkkı (A, B, C, D veya E) vererek cevaplayın.\n\n"
            prefix = header
            if n_shot > 0:
                prefix += "\n\n".join(
                    format_mc_item(r["question"], r["choices"], r["answer"])
                    for r in data[subj]["dev"][:n_shot]
                ) + "\n\n"
            rows = data[subj]["test"]
            prompts = [prefix + format_mc_item(r["question"], r["choices"]) for r in rows]
            golds = [r["answer"].strip().upper() for r in rows]
            c = 0
            bs = 4 if n_shot == 5 else 8
            idx = 0
            while idx < len(prompts):
                bp = prompts[idx : idx + bs]
                bg = golds[idx : idx + bs]
                try:
                    enc = tokenizer(bp, padding=True, truncation=True, max_length=4096, return_tensors="pt").to(model.device)
                    with torch.inference_mode():
                        lg = model(**enc).logits[:, -1, choice_token_ids].float()
                        preds = lg.argmax(dim=-1).tolist()
                    for p_i, g in zip(preds, bg):
                        if LETTERS[p_i] == g:
                            c += 1
                    idx += len(bp)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
            by_subj[subj] = round(100.0 * c / len(rows), 2)
            tot_c += c
            tot_n += len(rows)
        res[f"{n_shot}shot"] = {
            "overall_acc_pct": round(100.0 * tot_c / tot_n, 2),
            "by_subject": by_subj,
        }
    return res


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()
    task_dir = ensure_pr5005_tasks()
    mmlu_data = load_turkishmmlu()

    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB) | tf={transformers.__version__} | lm_eval={lm_eval.__version__}", flush=True)

    tm = TaskManager(include_path=str(task_dir))
    gsm_bs = 32 if vram_gb >= 38 else 8
    mc_bs = 16 if vram_gb >= 38 else 8

    out = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": "bfloat16",
        "protocol": "Base completion protocol (EleutherAI PR #5005 bilge_tr 0s MC + 5s GSM8K rp=1.0 + TurkishMMLU 0s/5s)",
        "models": {},
    }
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    prune_hf_model_cache()

    for mid in COMMUNITY_MODELS:
        if mid in out["models"] and out["models"][mid].get("status") == "ok":
            print(f"[Community] Skipping completed {mid}", flush=True)
            continue

        entry = {"model": mid, "results": {}}
        print(f"\n=== Evaluating {mid} (BF16) ===", flush=True)
        t0 = time.time()
        try:
            gc.collect()
            torch.cuda.empty_cache()
            tokenizer = AutoTokenizer.from_pretrained(mid)
            entry["has_chat_template"] = bool(getattr(tokenizer, "chat_template", None))
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            model.eval()
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.repetition_penalty = 1.0
                model.generation_config.do_sample = False
                for k in ("temperature", "top_p", "top_k"):
                    if hasattr(model.generation_config, k):
                        setattr(model.generation_config, k, None)

            # 1) TurkishMMLU (0-shot and 5-shot)
            entry["turkishmmlu"] = eval_turkishmmlu(model, tokenizer, mmlu_data)
            print(
                f"  TurkishMMLU: 0s={entry['turkishmmlu']['0shot']['overall_acc_pct']}% | 5s={entry['turkishmmlu']['5shot']['overall_acc_pct']}%",
                flush=True,
            )

            # 2) 4 MC tasks (0-shot)
            lm_mc = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=mc_bs, device="cuda:0")
            res_mc = lm_eval.simple_evaluate(
                model=lm_mc,
                tasks=MC_TASKS,
                num_fewshot=0,
                log_samples=False,
                task_manager=tm,
            )
            entry["results"].update(res_mc["results"])
            del lm_mc
            gc.collect()
            torch.cuda.empty_cache()

            # 3) GSM8K-TR (5-shot, rp=1.0)
            lm_g = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=gsm_bs, device="cuda:0")
            res_g = lm_eval.simple_evaluate(
                model=lm_g,
                tasks=["bilge_gsm8k_tr"],
                num_fewshot=5,
                gen_kwargs={"repetition_penalty": 1.0},
                log_samples=False,
                task_manager=tm,
            )
            entry["results"].update(res_g["results"])
            del lm_g, model
            entry["elapsed_s"] = round(time.time() - t0, 1)
            entry["status"] = "ok"
        except Exception as e:
            entry["status"] = "error"
            entry["error"] = str(e)
            print(f"  ERROR on {mid}: {e}", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
            out["models"][mid] = entry
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge9b_community_finetunes_bf16.json", tok)

    print("\n=== COMMUNITY BILGE-9B FINE-TUNES SUMMARY (BF16) ===", flush=True)
    for mid in COMMUNITY_MODELS:
        m = out["models"].get(mid, {})
        if m.get("status") != "ok":
            print(f"  {mid:44s} | status={m.get('status')} | err={m.get('error')}", flush=True)
            continue
        r = m["results"]
        tm_m = m["turkishmmlu"]
        print(
            f"  {mid:44s} | ARC-C={r['bilge_arc_challenge_tr']['acc,none']*100:.2f}/{r['bilge_arc_challenge_tr']['acc_norm,none']*100:.2f} | "
            f"ARC-MC={r['bilge_arc_challenge_tr_mc']['acc,none']*100:.2f} | "
            f"HS={r['bilge_hellaswag_tr']['acc,none']*100:.2f}/{r['bilge_hellaswag_tr']['acc_norm,none']*100:.2f} | "
            f"PIQA={r['bilge_piqa_tr']['acc,none']*100:.2f}/{r['bilge_piqa_tr']['acc_norm,none']*100:.2f} | "
            f"GSM8K={r['bilge_gsm8k_tr']['exact_match,strict-match']*100:.2f}/{r['bilge_gsm8k_tr']['exact_match,flexible-extract']*100:.2f} | "
            f"TrMMLU={tm_m['0shot']['overall_acc_pct']:.2f}/{tm_m['5shot']['overall_acc_pct']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
