#!/usr/bin/env python3
"""
Controlled Knowledge-vs-Format Diagnostic on BILGEM-AI/Bilge-9B-base (AYueksel/TurkishMMLU, 900 test items):
  Exp 1: Full-option Cloze scoring (acc, char-norm acc, token-norm acc) on TurkishMMLU across
         Bilge-9B-base, Qwen3-8B-Base, and glm-4-9b-hf (BF16).
  Exp 2: 5-way cyclic choice-order permutation & letter-prior bias audit on TurkishMMLU (4,500 passes)
         for Bilge-9B-base vs Qwen3-8B-Base (BF16).
  Exp 3: Zero-overlap format-only QLoRA diagnostic on Bilge-9B-base (trained strictly on disjoint
         non-high-school subjects from malhajar/mmlu_tr-v0.2, verified 0 exact overlap with TurkishMMLU),
         re-evaluated on TurkishMMLU (0s/5s) + bilge_tr MC/Cloze tasks to measure format lift vs forgetting.
"""
from __future__ import annotations

import gc
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_diag"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge9b_knowledge_vs_format.json"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")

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

# Strictly disjoint university/professional subjects in malhajar/mmlu_tr-v0.2 (0 overlap with Turkish high-school subjects)
DISJOINT_TRAIN_SUBJECTS = [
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


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("bitsandbytes", "bitsandbytes>=0.45.0"),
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
        cmd = (
            ["uv", "pip", "install", "--system", "-q", "-U", *need]
            if uv.returncode == 0
            else [sys.executable, "-m", "pip", "install", "-q", "-U", *need]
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


def score_cloze_batch(model, tokenizer, items: list[tuple[str, str]], bs: int = 8) -> list[tuple[float, int]]:
    """Compute exact sum log P(cont | ctx) and continuation token length for each (ctx, cont)."""
    import torch
    import torch.nn.functional as F

    # Tokenize context and full (context + continuation) carefully
    pairs = []
    for ctx, cont in items:
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=True)
        full_ids = tokenizer.encode(ctx + cont, add_special_tokens=True)
        # Ensure cont starts cleanly after ctx
        if len(full_ids) <= len(ctx_ids) or full_ids[: len(ctx_ids)] != ctx_ids:
            cont_ids = tokenizer.encode(cont, add_special_tokens=False)
            full_ids = ctx_ids + cont_ids
        cont_len = len(full_ids) - len(ctx_ids)
        if cont_len <= 0:
            cont_ids = tokenizer.encode(cont, add_special_tokens=False) or [tokenizer.eos_token_id]
            full_ids = ctx_ids + cont_ids
            cont_len = len(cont_ids)
        pairs.append((full_ids, len(ctx_ids), cont_len))

    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    results: list[tuple[float, int] | None] = [None] * len(pairs)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    idx = 0
    cur_bs = bs
    while idx < len(order):
        chunk = order[idx : idx + cur_bs]
        max_len = max(len(pairs[i][0]) for i in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for row_i, orig_i in enumerate(chunk):
            seq = pairs[orig_i][0]
            input_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[row_i, : len(seq)] = 1
        try:
            input_ids = input_ids.to(model.device)
            attn_mask = attn_mask.to(model.device)
            with torch.inference_mode():
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            for row_i, orig_i in enumerate(chunk):
                seq, ctx_len, cont_len = pairs[orig_i]
                # Position j predicts token j+1
                target_logits = logits[row_i, ctx_len - 1 : ctx_len - 1 + cont_len, :].float()
                log_probs = F.log_softmax(target_logits, dim=-1)
                target_ids = torch.tensor(seq[ctx_len : ctx_len + cont_len], device=model.device)
                ll = float(log_probs.gather(1, target_ids.unsqueeze(1)).sum().item())
                results[orig_i] = (ll, cont_len)
            idx += len(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[Cloze] OOM -> lowering bs to {cur_bs}", flush=True)

    return [r for r in results if r is not None]


def run_exp1_cloze(model, tokenizer, model_id: str, data: dict) -> dict:
    t0 = time.time()
    by_subject = {}
    tot_raw = tot_char = tot_tok = tot_n = 0
    for subj in SUBJECTS:
        rows = data[subj]["test"]
        items = []
        for r in rows:
            ctx = f"Soru: {r['question']}\nCevap:"
            for ch in r["choices"]:
                items.append((ctx, " " + ch.strip()))
        scores = score_cloze_batch(model, tokenizer, items, bs=10)
        c_raw = c_char = c_tok = 0
        for i, r in enumerate(rows):
            gold_idx = LETTERS.index(r["answer"].strip().upper())
            ch_scores = scores[i * 5 : (i + 1) * 5]
            raw_vals = [ll for ll, _ in ch_scores]
            char_vals = [ll / max(len(r["choices"][j].strip()), 1) for j, (ll, _) in enumerate(ch_scores)]
            tok_vals = [ll / max(tl, 1) for ll, tl in ch_scores]
            if max(range(5), key=lambda j: raw_vals[j]) == gold_idx:
                c_raw += 1
            if max(range(5), key=lambda j: char_vals[j]) == gold_idx:
                c_char += 1
            if max(range(5), key=lambda j: tok_vals[j]) == gold_idx:
                c_tok += 1
        by_subject[subj] = {
            "total": len(rows),
            "acc_raw_pct": round(100.0 * c_raw / len(rows), 2),
            "acc_char_norm_pct": round(100.0 * c_char / len(rows), 2),
            "acc_tok_norm_pct": round(100.0 * c_tok / len(rows), 2),
        }
        tot_raw += c_raw
        tot_char += c_char
        tot_tok += c_tok
        tot_n += len(rows)
    out = {
        "model": model_id,
        "total": tot_n,
        "acc_raw_pct": round(100.0 * tot_raw / tot_n, 2),
        "acc_char_norm_pct": round(100.0 * tot_char / tot_n, 2),
        "acc_tok_norm_pct": round(100.0 * tot_tok / tot_n, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "by_subject": by_subject,
    }
    print(
        f"[Exp1 Cloze] {model_id:28s} | raw={out['acc_raw_pct']}% | char_norm={out['acc_char_norm_pct']}% | tok_norm={out['acc_tok_norm_pct']}% ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


def run_exp2_permutation(model, tokenizer, model_id: str, data: dict) -> dict:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    choice_token_ids = [tokenizer.encode(f" {L}", add_special_tokens=False)[0] for L in LETTERS]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    letter_counts = Counter()
    shift_correct = [0] * 5
    debiased_correct = 0
    all5_consistent_content = 0
    all5_correct = 0
    total_q = 0

    for subj in SUBJECTS:
        header = f"Aşağıdaki {SUBJECT_TR[subj]} çoktan seçmeli sorusunu doğru şıkkı (A, B, C, D veya E) vererek cevaplayın.\n\n"
        rows = data[subj]["test"]
        # Build 5 cyclic shifts per question
        prompts = []
        meta = []
        for qi, r in enumerate(rows):
            gold_orig = LETTERS.index(r["answer"].strip().upper())
            for shift in range(5):
                # Position p holds original choice (p - shift) % 5
                rotated = [r["choices"][(p - shift) % 5] for p in range(5)]
                prompts.append(header + format_mc_item(r["question"], rotated))
                meta.append((qi, shift, gold_orig))

        # Batch forward pass
        all_probs = []
        bs = 8
        idx = 0
        while idx < len(prompts):
            batch_p = prompts[idx : idx + bs]
            try:
                enc = tokenizer(batch_p, padding=True, truncation=True, max_length=2048, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    logits = model(**enc).logits[:, -1, choice_token_ids].float()
                    probs = F.softmax(logits, dim=-1).cpu().tolist()
                all_probs.extend(probs)
                idx += len(batch_p)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)

        # Aggregate per question
        for qi, r in enumerate(rows):
            gold_orig = LETTERS.index(r["answer"].strip().upper())
            total_q += 1
            orig_prob_sum = [0.0] * 5
            pred_orig_indices = []
            for shift in range(5):
                probs = all_probs[qi * 5 + shift]
                pred_pos = max(range(5), key=lambda p: probs[p])
                letter_counts[LETTERS[pred_pos]] += 1
                pred_orig = (pred_pos - shift) % 5
                pred_orig_indices.append(pred_orig)
                if pred_orig == gold_orig:
                    shift_correct[shift] += 1
                for p in range(5):
                    orig_prob_sum[(p - shift) % 5] += probs[p]
            if max(range(5), key=lambda j: orig_prob_sum[j]) == gold_orig:
                debiased_correct += 1
            if len(set(pred_orig_indices)) == 1:
                all5_consistent_content += 1
                if pred_orig_indices[0] == gold_orig:
                    all5_correct += 1

    total_passes = total_q * 5
    letter_dist_pct = {L: round(100.0 * letter_counts[L] / total_passes, 2) for L in LETTERS}
    shift_accs = [round(100.0 * c / total_q, 2) for c in shift_correct]
    out = {
        "model": model_id,
        "total_questions": total_q,
        "total_passes": total_passes,
        "raw_shift0_acc_pct": shift_accs[0],
        "shift_accs_pct": shift_accs,
        "mean_shift_acc_pct": round(sum(shift_accs) / 5.0, 2),
        "debiased_cyclic_acc_pct": round(100.0 * debiased_correct / total_q, 2),
        "cyclic_bias_lift_pts": round((100.0 * debiased_correct / total_q) - shift_accs[0], 2),
        "all5_consistent_content_pct": round(100.0 * all5_consistent_content / total_q, 2),
        "all5_correct_pct": round(100.0 * all5_correct / total_q, 2),
        "predicted_letter_dist_pct": letter_dist_pct,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[Exp2 Perm] {model_id:28s} | shift0={out['raw_shift0_acc_pct']}% | debiased={out['debiased_cyclic_acc_pct']}% | "
        f"consistent5={out['all5_consistent_content_pct']}% | dist={letter_dist_pct}",
        flush=True,
    )
    return out


def eval_mc_turkishmmlu(model, tokenizer, data: dict) -> dict:
    import torch
    import torch.nn.functional as F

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


def run_exp3_format_lora(data: dict) -> dict:
    import datasets
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    rng = random.Random(42)

    # Collect disjoint MC formatting examples from malhajar/mmlu_tr-v0.2
    eval_questions = {
        r["question"].strip().casefold()
        for subj in SUBJECTS
        for r in data[subj]["test"]
    }
    train_examples = []
    loaded_subjects = []
    for subj in DISJOINT_TRAIN_SUBJECTS:
        try:
            ds = datasets.load_dataset("malhajar/mmlu_tr-v0.2", subj, split="test")
            count_s = 0
            for r in ds:
                q = str(r.get("question") or "").strip()
                choices = r.get("choices")
                ans = r.get("answer")
                if not q or not choices or len(choices) < 4:
                    continue
                if q.casefold() in eval_questions:
                    continue
                if isinstance(ans, int) and 0 <= ans < len(choices):
                    ans_letter = LETTERS[ans]
                elif isinstance(ans, str) and ans.strip().upper() in LETTERS[: len(choices)]:
                    ans_letter = ans.strip().upper()
                else:
                    continue
                # Randomly permute choice order to eliminate any source letter bias
                perm = list(range(len(choices)))
                rng.shuffle(perm)
                new_choices = [str(choices[p]).strip() for p in perm]
                new_ans = LETTERS[perm.index(LETTERS.index(ans_letter))]
                prompt = (
                    "Aşağıdaki çoktan seçmeli soruyu doğru şıkkı vererek cevaplayın.\n\n"
                    + format_mc_item(q, new_choices)
                )
                train_examples.append((prompt, " " + new_ans))
                count_s += 1
            if count_s:
                loaded_subjects.append((subj, count_s))
        except Exception as e:
            print(f"[Exp3] Skipping subject {subj}: {e}", flush=True)

    rng.shuffle(train_examples)
    train_examples = train_examples[:1200]
    print(
        f"[Exp3 LoRA] Loaded {len(train_examples)} disjoint MC format examples from {len(loaded_subjects)} subjects (0 overlap with TurkishMMLU)",
        flush=True,
    )

    model_id = "BILGEM-AI/Bilge-9B-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=qcfg, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    # Train 1 epoch on answer token ONLY (loss strictly on the single answer letter token!)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    grad_accum = 4
    model.train()
    opt.zero_grad()
    losses = []
    steps = 0
    for i, (prompt, ans_tok_str) in enumerate(train_examples):
        p_ids = tokenizer.encode(prompt, add_special_tokens=True, truncation=True, max_length=1024)
        a_ids = tokenizer.encode(ans_tok_str, add_special_tokens=False)
        full = torch.tensor([p_ids + a_ids], device=model.device)
        labels = torch.full_like(full, -100)
        labels[0, len(p_ids) :] = full[0, len(p_ids) :]
        out = model(input_ids=full, labels=labels)
        loss = out.loss / grad_accum
        loss.backward()
        losses.append(float(out.loss.item()))
        if (i + 1) % grad_accum == 0 or (i + 1) == len(train_examples):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            steps += 1
            if steps % 50 == 0 or steps == 1:
                avg_l = sum(losses[-40:]) / len(losses[-40:])
                print(f"[Exp3 LoRA] step {steps} ({i+1}/{len(train_examples)}) | recent_loss={avg_l:.4f}", flush=True)

    train_s = round(time.time() - t0, 1)
    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    # Re-evaluate on TurkishMMLU (0s/5s) + bilge_tr 4 MC tasks
    mmlu_after = eval_mc_turkishmmlu(model, tokenizer, data)
    print(
        f"[Exp3 LoRA] After format-only LoRA TurkishMMLU: 0s={mmlu_after['0shot']['overall_acc_pct']}% | 5s={mmlu_after['5shot']['overall_acc_pct']}%",
        flush=True,
    )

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
    tm = TaskManager(include_path=str(task_dir))
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, device="cuda:0")
    res_mc = lm_eval.simple_evaluate(
        model=lm,
        tasks=[
            "bilge_arc_challenge_tr",
            "bilge_arc_challenge_tr_mc",
            "bilge_hellaswag_tr",
            "bilge_piqa_tr",
        ],
        num_fewshot=0,
        log_samples=False,
        task_manager=tm,
    )

    del lm, model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "n_train_examples": len(train_examples),
        "n_disjoint_subjects": len(loaded_subjects),
        "optimizer_steps": steps,
        "train_seconds": train_s,
        "initial_loss_mean20": round(sum(losses[:20]) / 20, 4),
        "final_loss_mean20": round(sum(losses[-20:]) / 20, 4),
        "turkishmmlu_after": mmlu_after,
        "bilge_tr_after": res_mc["results"],
    }


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB) | transformers={transformers.__version__}", flush=True)

    data = load_turkishmmlu()
    out = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "exp1_cloze": {},
        "exp2_permutation": {},
        "exp3_format_lora": None,
    }
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    # Exp 1 + Exp 2 across BF16 models
    for mid, run_perm in [
        ("BILGEM-AI/Bilge-9B-base", True),
        ("Qwen/Qwen3-8B-Base", True),
        ("zai-org/glm-4-9b-hf", False),
    ]:
        need_c = mid not in out["exp1_cloze"]
        need_p = run_perm and mid not in out["exp2_permutation"]
        if not need_c and not need_p:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        print(f"\nLoading {mid} (BF16) ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(mid)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
        model.eval()
        if need_c:
            out["exp1_cloze"][mid] = run_exp1_cloze(model, tokenizer, mid, data)
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge9b_knowledge_vs_format.json", tok)
        if need_p:
            out["exp2_permutation"][mid] = run_exp2_permutation(model, tokenizer, mid, data)
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge9b_knowledge_vs_format.json", tok)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    if out.get("exp3_format_lora") is None:
        out["exp3_format_lora"] = run_exp3_format_lora(data)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        upload_json(OUT_JSON, "bilge9b_knowledge_vs_format.json", tok)

    print("\n=== KNOWLEDGE VS FORMAT SUMMARY ===", flush=True)
    for mid, r in out["exp1_cloze"].items():
        print(f"Cloze {mid:26s}: raw={r['acc_raw_pct']}% | char_norm={r['acc_char_norm_pct']}% | tok_norm={r['acc_tok_norm_pct']}%", flush=True)
    for mid, r in out["exp2_permutation"].items():
        print(f"Perm  {mid:26s}: shift0={r['raw_shift0_acc_pct']}% | debiased={r['debiased_cyclic_acc_pct']}% | lift={r['cyclic_bias_lift_pts']:+.2f} | consistent5={r['all5_consistent_content_pct']}% | dist={r['predicted_letter_dist_pct']}", flush=True)
    e3 = out["exp3_format_lora"]
    bt = e3["bilge_tr_after"]
    print(
        f"LoRA  Bilge-9B-base (NF4+format): TurkishMMLU 0s={e3['turkishmmlu_after']['0shot']['overall_acc_pct']}% 5s={e3['turkishmmlu_after']['5shot']['overall_acc_pct']}% | "
        f"ARC-C={bt['bilge_arc_challenge_tr']['acc,none']*100:.2f}/{bt['bilge_arc_challenge_tr']['acc_norm,none']*100:.2f} | "
        f"ARC-MC={bt['bilge_arc_challenge_tr_mc']['acc,none']*100:.2f} | "
        f"HS={bt['bilge_hellaswag_tr']['acc,none']*100:.2f}/{bt['bilge_hellaswag_tr']['acc_norm,none']*100:.2f} | "
        f"PIQA={bt['bilge_piqa_tr']['acc,none']*100:.2f}/{bt['bilge_piqa_tr']['acc_norm,none']*100:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
