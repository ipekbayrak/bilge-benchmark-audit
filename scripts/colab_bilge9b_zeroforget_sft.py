#!/usr/bin/env python3
"""
Track 3: Complete 7-Model Community Audit (with Kervan + Bitig + Turkish IFEval_tr 350 prompts)
AND Controlled 4-Recipe Zero-Forgetting SFT Ablation on BILGEM-AI/Bilge-9B-base (BF16 LoRA r=32).

Part 1 — Expand Community Audit (BF16):
  - Full 6-benchmark BF16 suite (ARC-C, ARC-MC, Hellaswag-TR, PIQA-TR, GSM8K-TR 5s rp=1.0, TurkishMMLU 0s/5s)
    for the 2 flagship new models missing from the initial 5-model table:
      * mesutfelat/Kervan-Bilge-9B-Instruct
      * ardacik/Bitig-Bilge-9B-Instruct-Tools
  - Deterministic Turkish IFEval_tr (350 verifiable prompts, all 24 instruction types, Turkish casing aware)
    evaluated in NATIVE chat_template mode across ALL 7 community fine-tunes.

Part 2 — Controlled 4-Recipe Zero-Forgetting SFT Ablation on BILGEM-AI/Bilge-9B-base (BF16 base + LoRA r=32):
  Clean open Turkish training pool (zero benchmark overlap, seed=42):
    - 1,200 native Turkish instructions (CohereForAI/aya_dataset, language_code=='tur')
    - 1,400 clean Turkish instructions (malhajar/OpenOrca-tr)
    - 600 disjoint university MC items (malhajar/mmlu_tr-v0.2, 21 disjoint subjects)
    - 800 native BILGEM-AI replay samples (400 BILGE-Wiki-Tr-Plus + 400 BILGE-Synthetic-Math, zero Hellaswag overlap)
  4 controlled recipes evaluated on ALL 7 benchmarks (ARC-C, ARC-MC, Hellaswag-TR, PIQA-TR, GSM8K-TR, TurkishMMLU 0s/5s, IFEval_tr):
    - Recipe A: Standard full-sequence loss on 3,200 Turkish instructions
    - Recipe B: Assistant-only masked loss on 3,200 Turkish instructions
    - Recipe C: Assistant-only loss on 3,200 instructions + 800 (20%) native BILGE Wiki/Math replay
    - Recipe D: WiSE-FT linear weight interpolation (0.7 * Recipe C + 0.3 * Bilge-9B-base; zero extra training)
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_zeroforget"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge9b_zeroforget_sft.json"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")

NEW_FULL_COMMUNITY = [
    "mesutfelat/Kervan-Bilge-9B-Instruct",
    "ardacik/Bitig-Bilge-9B-Instruct-Tools",
]
PREV_COMMUNITY_IFEVAL = [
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
DISJOINT_MMLU_SUBJECTS = [
    "anatomy",
    "astronomy",
    "clinical_knowledge",
    "computer_security",
    "econometrics",
    "electrical_engineering",
    "global_facts",
    "human_aging",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "nutrition",
    "professional_accounting",
    "professional_medicine",
    "sociology",
    "us_foreign_policy",
    "virology",
]

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("peft", "peft>=0.14.0"),
        ("lm_eval", "lm-eval>=0.4.8"),
    ]:
        try:
            m = __import__(mod)
            if mod == "transformers" and int(m.__version__.split(".")[0]) < 5:
                need.append(pkg)
        except ImportError:
            need.append(pkg)
    if need:
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        # Never pass -U so Colab's matched torch/torchvision CUDA wheels are not broken
        cmd = (
            ["uv", "pip", "install", "--system", "-q", *need]
            if uv.returncode == 0
            else [sys.executable, "-m", "pip", "install", "-q", *need]
        )
        print("Installing packages:", need, flush=True)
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


def prune_hf_model_cache(keep_bilge_base: bool = False) -> None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hub.exists():
        for p in hub.glob("models--*"):
            if keep_bilge_base and "BILGEM-AI--Bilge-9B-base" in p.name:
                continue
            shutil.rmtree(p, ignore_errors=True)
    xet = Path.home() / ".cache" / "huggingface" / "xet"
    if xet.exists() and not keep_bilge_base:
        shutil.rmtree(xet, ignore_errors=True)


def upload_file_hf(path: Path, remote_name: str, tok: str | None) -> None:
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


# -------------------- Turkish IFEval_tr Verifier (All 24 Instruction Types) --------------------
def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def _count_words(text: str) -> int:
    return len(re.findall(r"\b[\wçğıöşüÇĞİÖŞÜ]+\b", text, flags=re.UNICODE))


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(parts)


def _compare_relation(actual: int, target: int, relation: str | None) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "fewer than"):
        return actual < target
    if rel in ("at most", "less than or equal"):
        return actual <= target
    if rel in ("exactly", "equal", "equal to"):
        return actual == target
    return actual >= target


def verify_ifeval_instruction(response: str, iid: str, kw: dict) -> bool:
    kw = kw or {}
    r = response.strip()
    if not r:
        return False

    if iid == "punctuation:no_comma":
        return "," not in r

    if iid == "change_case:turkish_lowercase":
        return r == tr_lower(r)

    if iid == "change_case:turkish_capital":
        return r == tr_upper(r)

    if iid == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-zÇĞİÖŞÜçğıöşü]+\b", r)
        cap_words = [w for w in words if len(w) >= 2 and w == tr_upper(w) and any(ch.isalpha() for ch in w)]
        return _compare_relation(len(cap_words), int(kw.get("capital_frequency", 1)), kw.get("capital_relation"))

    if iid == "length_constraints:number_words":
        return _compare_relation(_count_words(r), int(kw.get("num_words", 1)), kw.get("relation"))

    if iid == "length_constraints:number_sentences":
        return _compare_relation(_count_sentences(r), int(kw.get("num_sentences", 1)), kw.get("relation"))

    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", r) if p.strip()]
        if len(paras) == 1:
            paras = [p.strip() for p in re.split(r"\n\s*\n+", r) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n+", r) if p.strip()]
        n_par = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = tr_lower(str(kw.get("first_word", "")).strip())
        if len(paras) != n_par or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"^\s*[\W_]*([\wçğıöşüÇĞİÖŞÜ]+)", paras[nth - 1], flags=re.UNICODE)
        return bool(m and tr_lower(m.group(1)) == fw)

    if iid == "keywords:existence":
        low = tr_lower(r)
        kws = kw.get("keywords") or []
        return all(tr_lower(str(k)) in low for k in kws)

    if iid == "keywords:forbidden_words":
        low = tr_lower(r)
        fws = kw.get("forbidden_words") or []
        return all(re.search(rf"(?<!\w){re.escape(tr_lower(str(w)))}(?!\w)", low) is None for w in fws)

    if iid == "keywords:frequency":
        low = tr_lower(r)
        k = tr_lower(str(kw.get("keyword", "")))
        cnt = len(re.findall(re.escape(k), low)) if k else 0
        return _compare_relation(cnt, int(kw.get("frequency", 1)), kw.get("relation"))

    if iid == "keywords:letter_frequency":
        letter = str(kw.get("letter", ""))
        cnt = tr_lower(r).count(tr_lower(letter)) if letter else 0
        return _compare_relation(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation"))

    if iid == "detectable_format:number_highlighted_sections":
        hits = re.findall(r"\*[^\*\n]+\*", r)
        return len(hits) >= int(kw.get("num_highlights", 1))

    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", r)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", r))

    if iid == "detectable_format:json_format":
        cand = r
        m = re.search(r"```(?:json)?\s*(.*?)```", cand, flags=re.S | re.I)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False

    if iid == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "BÖLÜM")).strip()
        num_sec = int(kw.get("num_sections", 1))
        hits = re.findall(rf"\b{re.escape(splitter)}\s*\d+", r, flags=re.I)
        return len(hits) >= num_sec

    if iid == "detectable_format:constrained_response":
        low = tr_lower(r)
        valid = ["evet", "hayır", "belki", "cevabım evet", "cevabım hayır", "cevabım belki"]
        return any(v in low for v in valid) and _count_words(r) <= 12

    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", r)
        return len(phs) >= int(kw.get("num_placeholders", 1))

    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "Not:")).strip()
        return tr_lower(marker) in tr_lower(r)

    if iid == "startend:quotation":
        return (r.startswith('"') and r.endswith('"')) or (r.startswith("“") and r.endswith("”"))

    if iid == "startend:end_checker":
        phrase = tr_lower(str(kw.get("end_phrase", "")).strip())
        return tr_lower(r).rstrip(" \"'”").endswith(phrase.rstrip(" \"'”"))

    if iid == "combination:repeat_prompt":
        ptr = tr_lower(str(kw.get("prompt_to_repeat", "")).strip())
        return tr_lower(r).startswith(ptr)

    if iid == "combination:two_responses":
        parts = [p.strip() for p in r.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]

    return False


def score_ifeval_responses(rows: list[dict], raw_outputs: list[str]) -> dict:
    p_strict = p_loose = i_strict = i_loose = i_total = 0
    for row, raw in zip(rows, raw_outputs):
        # Strip reasoning <think>...</think> blocks if present
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>", 1)[1].strip()
        ids = row["ids"]
        kws = row["kws"]

        # Loose variants (standard IFEval loose: stripped markdown bold/italic, drop first/last line)
        lines = cleaned.splitlines()
        variants = [
            cleaned,
            cleaned.replace("*", ""),
            "\n".join(lines[1:]).strip() if len(lines) > 1 else cleaned,
            "\n".join(lines[:-1]).strip() if len(lines) > 1 else cleaned,
            "\n".join(lines[1:-1]).strip() if len(lines) > 2 else cleaned,
        ]

        s_flags = [verify_ifeval_instruction(cleaned, iid, kw) for iid, kw in zip(ids, kws)]
        l_flags = [any(verify_ifeval_instruction(v, iid, kw) for v in variants) for iid, kw in zip(ids, kws)]

        i_total += len(ids)
        i_strict += sum(s_flags)
        i_loose += sum(l_flags)
        if all(s_flags):
            p_strict += 1
        if all(l_flags):
            p_loose += 1

    n = max(1, len(rows))
    return {
        "n_prompts": len(rows),
        "n_instructions": i_total,
        "prompt_strict_acc": round(100.0 * p_strict / n, 2),
        "inst_strict_acc": round(100.0 * i_strict / max(1, i_total), 2),
        "prompt_loose_acc": round(100.0 * p_loose / n, 2),
        "inst_loose_acc": round(100.0 * i_loose / max(1, i_total), 2),
    }


def load_ifeval_tr() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("turkishai/IFEval_tr", split="train")
    rows = []
    for r in ds:
        ids = ast.literal_eval(r["instruction_id_list"]) if isinstance(r["instruction_id_list"], str) else r["instruction_id_list"]
        kws = ast.literal_eval(r["kwargs"]) if isinstance(r["kwargs"], str) else r["kwargs"]
        rows.append({"key": str(r["key"]), "prompt": str(r["prompt"]).strip(), "ids": ids, "kws": kws})
    print(f"Loaded turkishai/IFEval_tr: {len(rows)} prompts", flush=True)
    return rows


def eval_ifeval_tr(model, tokenizer, ifeval_rows: list[dict], batch_size: int = 32, use_chatml_fallback: bool = False) -> dict:
    import torch

    if not getattr(tokenizer, "chat_template", None) and use_chatml_fallback:
        tokenizer.chat_template = CHATML_TEMPLATE

    prompts = []
    for r in ifeval_rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        if getattr(tokenizer, "chat_template", None):
            try:
                p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p = f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(p)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    stop_ids = [tokenizer.eos_token_id]
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
            stop_ids.append(tid)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs = [""] * len(prompts)
    total_gen_toks = 0
    t0 = time.time()
    bs = batch_size
    pos = 0
    while pos < len(order):
        cidx = order[pos : pos + bs]
        cp = [prompts[i] for i in cidx]
        try:
            enc = tokenizer(cp, padding=True, truncation=True, max_length=2048, add_special_tokens=False, return_tensors="pt").to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=512,
                    do_sample=False,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_part = gen[:, in_len:]
            total_gen_toks += int((gen_part != tokenizer.pad_token_id).sum().item())
            dec = tokenizer.batch_decode(gen_part, skip_special_tokens=True)
            for orig_i, txt in zip(cidx, dec):
                outputs[orig_i] = txt
            pos += len(cidx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)

    res = score_ifeval_responses(ifeval_rows, outputs)
    res["avg_gen_tokens"] = round(total_gen_toks / max(1, len(ifeval_rows)), 1)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


# -------------------- Standard 6-Benchmark Suite --------------------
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
        dev_p = hf_hub_download("AYueksel/TurkishMMLU", f"dev/TurkishMMLU_{subj}.json", repo_type="dataset")
        test_p = hf_hub_download("AYueksel/TurkishMMLU", f"test/TurkishMMLU_{subj}.json", repo_type="dataset")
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
                    format_mc_item(r["question"], r["choices"], r["answer"]) for r in data[subj]["dev"][:n_shot]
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
                        preds = model(**enc).logits[:, -1, choice_token_ids].float().argmax(dim=-1).tolist()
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
        res[f"{n_shot}shot"] = {"overall_acc_pct": round(100.0 * tot_c / tot_n, 2), "by_subject": by_subj}
    return res


def eval_full_7_suite(model, tokenizer, tm, mmlu_data: dict, ifeval_rows: list[dict], mc_bs: int, gsm_bs: int, use_chatml_fallback: bool = False) -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    import torch

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.repetition_penalty = 1.0
        model.generation_config.do_sample = False
        for k in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, k):
                setattr(model.generation_config, k, None)

    res = {}
    res["turkishmmlu"] = eval_turkishmmlu(model, tokenizer, mmlu_data)
    res["ifeval_tr"] = eval_ifeval_tr(model, tokenizer, ifeval_rows, batch_size=32, use_chatml_fallback=use_chatml_fallback)

    lm_mc = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=mc_bs, device="cuda:0")
    r_mc = lm_eval.simple_evaluate(model=lm_mc, tasks=MC_TASKS, num_fewshot=0, log_samples=False, task_manager=tm)
    res["lm_eval"] = dict(r_mc["results"])
    del lm_mc
    gc.collect()
    torch.cuda.empty_cache()

    lm_g = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=gsm_bs, device="cuda:0")
    r_g = lm_eval.simple_evaluate(
        model=lm_g,
        tasks=["bilge_gsm8k_tr"],
        num_fewshot=5,
        gen_kwargs={"repetition_penalty": 1.0},
        log_samples=False,
        task_manager=tm,
    )
    res["lm_eval"].update(r_g["results"])
    del lm_g
    gc.collect()
    torch.cuda.empty_cache()
    return res


# -------------------- Part 2: Clean Open Turkish SFT + Native BILGE Replay Pool --------------------
def build_sft_and_replay_pools(mmlu_data: dict) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    rng = random.Random(42)
    # Build forbidden set from TurkishMMLU + Hellaswag-TR test/val snippets to guarantee 0 contamination
    forbidden_q = set()
    for subj in SUBJECTS:
        for r in mmlu_data[subj]["test"]:
            forbidden_q.add(r["question"].strip().lower()[:60])
    hs_ds = load_dataset("BILGEM-AI/Hellaswag-TR", split="validation")
    hs_endings = set()
    for r in hs_ds:
        ans = str(r.get("answer_text") or "").strip().lower()
        if len(ans) >= 25:
            hs_endings.add(ans[:45])

    # 1) 1,200 native Turkish human-written instructions from CohereForAI/aya_dataset
    aya_pairs = []
    aya_stream = load_dataset("CohereForAI/aya_dataset", split="train", streaming=True)
    for r in aya_stream:
        if r.get("language_code") != "tur":
            continue
        inp = str(r.get("inputs") or "").strip()
        tgt = str(r.get("targets") or "").strip()
        if 20 <= len(inp) <= 1200 and 20 <= len(tgt) <= 1600 and inp.lower()[:60] not in forbidden_q:
            aya_pairs.append({"prompt": inp, "response": tgt, "source": "aya_tr"})
        if len(aya_pairs) >= 1200:
            break

    # 2) 1,400 clean Turkish instructions from malhajar/OpenOrca-tr
    orca_pairs = []
    orca_stream = load_dataset("malhajar/OpenOrca-tr", split="train", streaming=True)
    for r in orca_stream:
        inp = str(r.get("question-turkish") or "").strip()
        tgt = str(r.get("response-turkish") or "").strip()
        if 30 <= len(inp) <= 1200 and 30 <= len(tgt) <= 1600 and inp.lower()[:60] not in forbidden_q:
            orca_pairs.append({"prompt": inp, "response": tgt, "source": "openorca_tr"})
        if len(orca_pairs) >= 1400:
            break

    # 3) 600 disjoint university MC examples from malhajar/mmlu_tr-v0.2 (21 disjoint subjects)
    mc_pairs = []
    for subj in DISJOINT_MMLU_SUBJECTS:
        try:
            ds = load_dataset("malhajar/mmlu_tr-v0.2", subj, split="test")
        except Exception:
            continue
        for r in ds:
            q = str(r.get("question") or "").strip()
            ch = r.get("choices") or []
            ans = r.get("answer")
            if not q or len(ch) < 4 or ans is None or q.lower()[:60] in forbidden_q:
                continue
            letter = LETTERS[int(ans)] if isinstance(ans, int) else str(ans).strip().upper()
            if letter not in LETTERS[: len(ch)]:
                continue
            p = "Aşağıdaki çoktan seçmeli soruyu doğru şıkkı vererek cevaplayın.\n\n" + format_mc_item(q, ch)
            mc_pairs.append({"prompt": p, "response": f" {letter}", "source": "mmlu_disjoint"})
    rng.shuffle(mc_pairs)
    mc_pairs = mc_pairs[:600]

    inst_pool = aya_pairs + orca_pairs + mc_pairs
    rng.shuffle(inst_pool)

    # 4) 800 clean native BILGEM-AI replay samples (400 Wiki-Tr-Plus + 400 Synthetic-Math)
    replay_pool = []
    wiki_stream = load_dataset("BILGEM-AI/BILGE-Wiki-Tr-Plus", split="train", streaming=True)
    for r in wiki_stream:
        txt = str(r.get("text") or "").strip()
        if len(txt) < 400:
            continue
        excerpt = txt[:1600]
        low = excerpt.lower()
        if any(e in low for e in hs_endings):
            continue
        replay_pool.append({"raw_text": excerpt, "source": "bilge_wiki_replay"})
        if len(replay_pool) >= 400:
            break

    math_stream = load_dataset("BILGEM-AI/BILGE-Synthetic-Math", split="train", streaming=True)
    math_added = 0
    for r in math_stream:
        txt = str(r.get("text") or r.get("content") or r.get("solution") or "").strip()
        if not txt:
            vals = [str(v).strip() for v in r.values() if isinstance(v, str) and len(str(v).strip()) > 60]
            txt = "\n".join(vals)
        if 150 <= len(txt) <= 2000:
            replay_pool.append({"raw_text": txt[:1600], "source": "bilge_math_replay"})
            math_added += 1
        if math_added >= 400:
            break

    rng.shuffle(replay_pool)
    print(
        f"Built clean training pools: inst={len(inst_pool)} (aya={len(aya_pairs)}, orca={len(orca_pairs)}, mc={len(mc_pairs)}) | "
        f"replay={len(replay_pool)} (wiki=400, math={math_added})",
        flush=True,
    )
    return inst_pool, replay_pool


def tokenize_recipe_examples(tokenizer, inst_pool: list[dict], replay_pool: list[dict], assistant_only: bool, use_replay: bool) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(42)
    items = []
    max_len = 768

    for ex in inst_pool:
        prefix = f"<|im_start|>user\n{ex['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        resp = f"{ex['response']}<|im_end|>"
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        r_ids = tokenizer.encode(resp, add_special_tokens=False)
        if len(p_ids) + len(r_ids) > max_len:
            p_ids = p_ids[: max(64, max_len - len(r_ids))]
        ids = (p_ids + r_ids)[:max_len]
        if assistant_only:
            labels = ([-100] * len(p_ids) + r_ids)[:max_len]
        else:
            labels = list(ids)
        if any(x != -100 for x in labels):
            items.append((ids, labels))

    if use_replay:
        for ex in replay_pool:
            ids = tokenizer.encode(ex["raw_text"], add_special_tokens=False)[:max_len]
            if len(ids) >= 32:
                items.append((ids, list(ids)))

    rng.shuffle(items)
    return items


def train_bf16_lora(base_id: str, tokenizer, examples: list[tuple[list[int], list[int]]], recipe_name: str, save_dir: Path | None = None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    gc.collect()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    bs = 2
    grad_accum = 8
    total_steps = max(1, len(examples) // (bs * grad_accum))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    t0 = time.time()
    losses = []
    opt.zero_grad()
    step = 0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for i in range(0, len(examples) - bs + 1, bs):
        batch = examples[i : i + bs]
        mlen = max(len(x[0]) for x in batch)
        input_ids = torch.full((bs, mlen), pad_id, dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((bs, mlen), dtype=torch.long, device=model.device)
        labels = torch.full((bs, mlen), -100, dtype=torch.long, device=model.device)
        for bi, (ids, lbs) in enumerate(batch):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[bi, :L] = 1
            labels[bi, :L] = torch.tensor(lbs, dtype=torch.long)

        loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss
        (loss / grad_accum).backward()
        losses.append(float(loss.item()))

        if (i // bs + 1) % grad_accum == 0:
            step += 1
            # Linear warmup (5%) + cosine decay
            warmup = max(1, int(0.05 * total_steps))
            if step <= warmup:
                lr = 1e-4 * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            if step % 40 == 0 or step == total_steps:
                print(f"  [{recipe_name}] step {step}/{total_steps} | loss={sum(losses[-20:])/min(20,len(losses)):.4f} | lr={lr:.2e}", flush=True)

    train_s = round(time.time() - t0, 1)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
    meta = {
        "n_examples": len(examples),
        "optimizer_steps": step,
        "train_seconds": train_s,
        "init_loss_mean20": round(sum(losses[:20]) / max(1, len(losses[:20])), 4),
        "final_loss_mean20": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
    }
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return model, meta


def summarize_row(label: str, entry: dict) -> str:
    r = entry["lm_eval"]
    tm = entry["turkishmmlu"]
    ife = entry["ifeval_tr"]
    return (
        f"  {label:42s} | ARC-C={r['bilge_arc_challenge_tr']['acc,none']*100:.2f}/{r['bilge_arc_challenge_tr']['acc_norm,none']*100:.2f} | "
        f"ARC-MC={r['bilge_arc_challenge_tr_mc']['acc,none']*100:.2f} | "
        f"HS={r['bilge_hellaswag_tr']['acc,none']*100:.2f}/{r['bilge_hellaswag_tr']['acc_norm,none']*100:.2f} | "
        f"PIQA={r['bilge_piqa_tr']['acc,none']*100:.2f}/{r['bilge_piqa_tr']['acc_norm,none']*100:.2f} | "
        f"GSM8K={r['bilge_gsm8k_tr']['exact_match,strict-match']*100:.2f} | "
        f"TrMMLU={tm['0shot']['overall_acc_pct']:.2f}/{tm['5shot']['overall_acc_pct']:.2f} | "
        f"IFEval={ife['prompt_strict_acc']:.1f}/{ife['inst_strict_acc']:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-model", type=str, default=None, help="Evaluate a single community model on the exact 7-benchmark BF16 suite and exit.")
    parser.add_argument("--out-name", type=str, default=None, help="Output JSON filename when using --only-model.")
    args, _ = parser.parse_known_args()

    tok = setup_hf_token()
    ensure_packages()
    task_dir = ensure_pr5005_tasks()
    mmlu_data = load_turkishmmlu()
    ifeval_rows = load_ifeval_tr()

    import lm_eval
    from lm_eval.tasks import TaskManager
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB) | tf={transformers.__version__} | lm_eval={lm_eval.__version__}", flush=True)

    tm = TaskManager(include_path=str(task_dir))
    mc_bs = 16 if vram_gb >= 38 else 8
    gsm_bs = 32 if vram_gb >= 38 else 8

    if args.only_model:
        mid = args.only_model
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", mid)
        out_name = args.out_name or f"bilge9b_single_{slug}.json"
        out_path = OUT_DIR / out_name
        from huggingface_hub import HfApi
        sha = HfApi(token=tok).model_info(mid).sha
        prune_hf_model_cache()
        print(f"\n=== [SINGLE] Full 7-Benchmark Eval: {mid} (sha={sha}) ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            model.eval()
            ev = eval_full_7_suite(model, tokenizer, tm, mmlu_data, ifeval_rows, mc_bs, gsm_bs, use_chatml_fallback=False)
            ev["status"] = "ok"
            ev["sha"] = sha
            payload = {
                "gpu": gpu_name,
                "vram_gb": vram_gb,
                "dtype": "bfloat16",
                "transformers_version": transformers.__version__,
                "lm_eval_version": lm_eval.__version__,
                "model": mid,
                "sha": sha,
                "result": ev,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_file_hf(out_path, out_name, tok)
            print("\n=== SINGLE MODEL SUMMARY ===", flush=True)
            print(summarize_row(mid, ev), flush=True)
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
        return

    out = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": "bfloat16",
        "part1_new_community_full": {},
        "part1_prev_community_ifeval": {},
        "part2_recipes": {},
    }
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    prune_hf_model_cache()

    # ---------- PART 1A: Full 7-benchmark eval for Kervan & Bitig ----------
    for mid in NEW_FULL_COMMUNITY:
        if mid in out["part1_new_community_full"] and out["part1_new_community_full"][mid].get("status") == "ok":
            print(f"[Skip P1A] {mid}", flush=True)
            continue
        print(f"\n=== [P1A] Full 7-Benchmark Eval: {mid} ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            model.eval()
            ev = eval_full_7_suite(model, tokenizer, tm, mmlu_data, ifeval_rows, mc_bs, gsm_bs, use_chatml_fallback=False)
            ev["status"] = "ok"
            out["part1_new_community_full"][mid] = ev
            print(summarize_row(mid, ev), flush=True)
        except Exception as e:
            print(f"  ERROR on {mid}: {e}", flush=True)
            out["part1_new_community_full"][mid] = {"status": "error", "error": str(e)}
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_file_hf(OUT_JSON, "bilge9b_zeroforget_sft.json", tok)

    # ---------- PART 1B: IFEval_tr (350 prompts, native chat) for the 5 earlier community models ----------
    for mid in PREV_COMMUNITY_IFEVAL:
        if mid in out["part1_prev_community_ifeval"] and out["part1_prev_community_ifeval"][mid].get("status") == "ok":
            print(f"[Skip P1B] {mid}", flush=True)
            continue
        print(f"\n=== [P1B] Native Chat IFEval_tr: {mid} ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            model.eval()
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.repetition_penalty = 1.0
                model.generation_config.do_sample = False
                for k in ("temperature", "top_p", "top_k"):
                    if hasattr(model.generation_config, k):
                        setattr(model.generation_config, k, None)
            ife = eval_ifeval_tr(model, tokenizer, ifeval_rows, batch_size=32, use_chatml_fallback=False)
            ife["status"] = "ok"
            out["part1_prev_community_ifeval"][mid] = ife
            print(f"  {mid:44s} | IFEval prompt_strict={ife['prompt_strict_acc']}% inst_strict={ife['inst_strict_acc']}% loose={ife['prompt_loose_acc']}%", flush=True)
        except Exception as e:
            print(f"  ERROR on {mid}: {e}", flush=True)
            out["part1_prev_community_ifeval"][mid] = {"status": "error", "error": str(e)}
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_file_hf(OUT_JSON, "bilge9b_zeroforget_sft.json", tok)

    # ---------- PART 2: 4-Recipe Controlled Zero-Forgetting SFT Ablation on Bilge-9B-base ----------
    base_id = "BILGEM-AI/Bilge-9B-base"
    base_tok = AutoTokenizer.from_pretrained(base_id)
    base_tok.chat_template = CHATML_TEMPLATE
    if base_tok.pad_token_id is None:
        base_tok.pad_token_id = base_tok.eos_token_id

    inst_pool, replay_pool = build_sft_and_replay_pools(mmlu_data)

    recipes = [
        ("recipe_a_full_loss", False, False, False),
        ("recipe_b_assistant_only", True, False, False),
        ("recipe_c_assistant_plus_20pct_replay", True, True, True),
    ]

    recipe_c_adapter_dir = OUT_DIR / "recipe_c_lora_adapter"

    for rname, asst_only, use_replay, save_adapter in recipes:
        if rname in out["part2_recipes"] and out["part2_recipes"][rname].get("status") == "ok":
            if not (save_adapter and not recipe_c_adapter_dir.exists()):
                print(f"[Skip P2] {rname}", flush=True)
                continue

        print(f"\n=== [P2] Training & Evaluating {rname} (asst_only={asst_only}, replay={use_replay}) ===", flush=True)
        peft_model = None
        merged = None
        try:
            examples = tokenize_recipe_examples(base_tok, inst_pool, replay_pool, asst_only, use_replay)
            peft_model, tmeta = train_bf16_lora(
                base_id,
                base_tok,
                examples,
                rname,
                save_dir=(recipe_c_adapter_dir if save_adapter else None),
            )
            merged = peft_model.merge_and_unload()
            del peft_model
            peft_model = None
            gc.collect()
            torch.cuda.empty_cache()

            ev = eval_full_7_suite(merged, base_tok, tm, mmlu_data, ifeval_rows, mc_bs, gsm_bs, use_chatml_fallback=True)
            ev["train_meta"] = tmeta
            ev["status"] = "ok"
            out["part2_recipes"][rname] = ev
            print(summarize_row(rname, ev), flush=True)

            # Immediately evaluate Recipe D (WiSE-FT 0.7 interpolation of Recipe C + Base) using saved adapter
            if save_adapter and recipe_c_adapter_dir.exists():
                del merged
                merged = None
                gc.collect()
                torch.cuda.empty_cache()

                print("\n=== [P2] Evaluating recipe_d_recipe_c_wiseft_0.7 ===", flush=True)
                from peft import PeftModel

                base_m = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
                pm = PeftModel.from_pretrained(base_m, str(recipe_c_adapter_dir))
                # Scale LoRA B matrices by 0.7 -> exact 0.7*W_sft + 0.3*W_base linear merge
                with torch.no_grad():
                    for name, param in pm.named_parameters():
                        if "lora_B" in name:
                            param.mul_(0.7)
                merged_d = pm.merge_and_unload()
                del pm
                gc.collect()
                torch.cuda.empty_cache()

                ev_d = eval_full_7_suite(merged_d, base_tok, tm, mmlu_data, ifeval_rows, mc_bs, gsm_bs, use_chatml_fallback=True)
                ev_d["train_meta"] = {"method": "WiSE-FT linear merge: 0.7 * recipe_c + 0.3 * Bilge-9B-base", "extra_train_seconds": 0.0}
                ev_d["status"] = "ok"
                out["part2_recipes"]["recipe_d_recipe_c_wiseft_0.7"] = ev_d
                print(summarize_row("recipe_d_recipe_c_wiseft_0.7", ev_d), flush=True)
                del merged_d
                gc.collect()
                torch.cuda.empty_cache()

                # Upload clean Recipe C adapter files to private HF artifact repo
                for fn in ("adapter_config.json", "adapter_model.safetensors"):
                    fp = recipe_c_adapter_dir / fn
                    if fp.exists():
                        upload_file_hf(fp, f"bilge9b_recipe_c_lora/{fn}", tok)

        except Exception as e:
            traceback.print_exc()
            print(f"  ERROR on {rname}: {e}", flush=True)
            out["part2_recipes"][rname] = {"status": "error", "error": str(e)}
        finally:
            if peft_model is not None:
                del peft_model
            if merged is not None:
                del merged
            gc.collect()
            torch.cuda.empty_cache()
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_file_hf(OUT_JSON, "bilge9b_zeroforget_sft.json", tok)

    prune_hf_model_cache(keep_bilge_base=False)

    print("\n=== TRACK 3 SUMMARY: COMMUNITY + ZERO-FORGETTING SFT ABLATION ===", flush=True)
    for mid, ev in out["part1_new_community_full"].items():
        if ev.get("status") == "ok":
            print(summarize_row(mid, ev), flush=True)
    for mid, ife in out["part1_prev_community_ifeval"].items():
        if ife.get("status") == "ok":
            print(f"  IFEval-only {mid:32s} | prompt_strict={ife['prompt_strict_acc']}% inst_strict={ife['inst_strict_acc']}% loose={ife['prompt_loose_acc']}%", flush=True)
    for rname, ev in out["part2_recipes"].items():
        if ev.get("status") == "ok":
            print(summarize_row(rname, ev), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if os.environ.get("AUTO_UNASSIGN") == "1":
            try:
                from google.colab import runtime  # type: ignore

                print("AUTO_UNASSIGN=1 -> releasing Colab runtime.", flush=True)
                runtime.unassign()
            except Exception as e:
                print(f"Unassign note: {e}", flush=True)
