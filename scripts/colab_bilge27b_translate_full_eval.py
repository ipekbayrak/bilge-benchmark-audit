#!/usr/bin/env python3
"""
Track 2: Full Bidirectional (EN <-> TR) COMET-DA & Long-Paragraph Fidelity Audit
for BILGEM-AI/Bilge-gemma3-27b-translate vs unsloth/gemma-3-27b-it vs Qwen/Qwen3-14B vs facebook/nllb-200-3.3B.

Benchmarks (5,199 translations per model):
  - FLORES-200 devtest (mteb/FloresBitextMining): all 1,012 EN->TR + all 1,012 TR->EN
  - NTREX-128 test (mteb/NTREXBitextMining): first 600 EN->TR + first 600 TR->EN
  - EA-MT-Benchmark-1375 (BILGEM-AI/EA-MT-Benchmark-1375): all 1,375 EN->TR (+ exact M-ETA!)
  - Long-Paragraph Stress Test (200 multi-sentence paragraphs, 5 consecutive NTREX sentences joined):
    100 EN->TR + 100 TR->EN

Metrics:
  - Unbabel/wmt22-comet-da (neural COMET-DA, matching official model card metric family)
  - sacrebleu chrF++ & BLEU
  - M-ETA entity accuracy (EA-MT-1375)
  - Enterprise failure diagnostics: numeric preservation, severe omission (<0.55x),
    over-generation/chatter (>1.80x or meta-prefix), repetition loop (6-gram >=3x), speed & peak VRAM.

Precision policy:
  - Uses native BF16 for 27B models automatically when GPU VRAM >= 62 GB (RTX PRO 6000 96GB / A100 80GB).
  - Gracefully uses 8-bit (LLM.int8) for 27B models on 40GB A100, and BF16 for <=14B models.
"""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_translate"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge27b_translate_full_eval.json"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")

MODEL_SPECS = [
    {"id": "BILGEM-AI/Bilge-gemma3-27b-translate", "slug": "bilge_27b_translate", "kind": "gemma_chat", "is_27b": True},
    {"id": "unsloth/gemma-3-27b-it", "slug": "gemma3_27b_it_base", "kind": "gemma_chat", "is_27b": True},
    {"id": "Qwen/Qwen3-14B", "slug": "qwen3_14b", "kind": "qwen3_chat", "is_27b": False},
    {"id": "facebook/nllb-200-3.3B", "slug": "nllb_200_3_3b", "kind": "nllb", "is_27b": False},
]


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("bitsandbytes", "bitsandbytes>=0.45.0"),
        ("sacrebleu", "sacrebleu>=2.4.0"),
        ("sentencepiece", "sentencepiece"),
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


def run_comet_in_isolated_venv(benches_path: Path, out_dir: Path, out_json: Path, slugs_to_mids: list[tuple[str, str]]) -> None:
    """Install unbabel-comet in an isolated venv (avoids transformers<5 / numpy<2 conflicts) and score all saved splits."""
    venv_dir = Path("/tmp/comet-venv")
    venv_py = venv_dir / "bin" / "python"
    if not venv_py.exists():
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        if uv.returncode == 0:
            subprocess.run(["uv", "venv", str(venv_dir)], check=True)
            subprocess.run(
                ["uv", "pip", "install", "--python", str(venv_py), "-q", "unbabel-comet>=2.2.0"],
                check=True,
            )
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
            subprocess.run([str(venv_py), "-m", "pip", "install", "-q", "unbabel-comet>=2.2.0"], check=True)

    scorer_script = out_dir / "_run_comet_scorer.py"
    scorer_script.write_text(
        """
import json, os, sys
from pathlib import Path
from comet import download_model, load_from_checkpoint

benches_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_json = Path(sys.argv[3])
pairs = json.loads(sys.argv[4])

benches = json.loads(benches_path.read_text(encoding="utf-8"))
out = json.loads(out_json.read_text(encoding="utf-8"))

ckpt_path = download_model("Unbabel/wmt22-comet-da")
comet_model = load_from_checkpoint(ckpt_path)

for slug, mid in pairs:
    pred_file = out_dir / f"preds_{slug}.json"
    if mid not in out["models"] or out["models"][mid].get("gen_status") != "ok" or not pred_file.exists():
        continue
    preds_all = json.loads(pred_file.read_text(encoding="utf-8"))
    for bname, bdata in benches.items():
        if "comet_da" in out["models"][mid]["splits"][bname]:
            continue
        hyps = preds_all[bname]
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(bdata["src"], hyps, bdata["ref"])]
        res = comet_model.predict(data, batch_size=64, gpus=1, progress_bar=False)
        score = round(float(res.system_score) * 100.0, 2)
        out["models"][mid]["splits"][bname]["comet_da"] = score
        print(f"  COMET-DA {slug:20s} | {bname:15s} = {score:.2f}", flush=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
""",
        encoding="utf-8",
    )
    subprocess.run(
        [str(venv_py), str(scorer_script), str(benches_path), str(out_dir), str(out_json), json.dumps(slugs_to_mids)],
        check=True,
    )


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
    if hub.exists():
        for p in hub.glob("models--*"):
            # Keep COMET model if already cached; remove large LLMs
            if "comet" not in p.name.lower():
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


def load_benchmarks() -> dict[str, dict]:
    from datasets import load_dataset

    benches = {}

    flores = load_dataset("mteb/FloresBitextMining", split="devtest")
    en_f = [str(r["eng_Latn"]).strip() for r in flores]
    tr_f = [str(r["tur_Latn"]).strip() for r in flores]
    benches["flores_en_tr"] = {"src": en_f, "ref": tr_f, "src_lang": "en", "tgt_lang": "tr", "max_new_tokens": 256}
    benches["flores_tr_en"] = {"src": tr_f, "ref": en_f, "src_lang": "tr", "tgt_lang": "en", "max_new_tokens": 256}

    ntrex = load_dataset("mteb/NTREXBitextMining", split="test")
    en_n = [str(r["eng_Latn"]).strip() for r in ntrex]
    tr_n = [str(r["tur_Latn"]).strip() for r in ntrex]
    benches["ntrex_en_tr"] = {"src": en_n[:600], "ref": tr_n[:600], "src_lang": "en", "tgt_lang": "tr", "max_new_tokens": 256}
    benches["ntrex_tr_en"] = {"src": tr_n[:600], "ref": en_n[:600], "src_lang": "tr", "tgt_lang": "en", "max_new_tokens": 256}

    # Long multi-sentence paragraphs (100 EN->TR + 100 TR->EN, 5 consecutive NTREX sentences joined)
    lp_en, lp_tr = [], []
    for i in range(600, 1100, 5):
        lp_en.append(" ".join(en_n[i : i + 5]))
        lp_tr.append(" ".join(tr_n[i : i + 5]))
    benches["longpara_en_tr"] = {"src": lp_en, "ref": lp_tr, "src_lang": "en", "tgt_lang": "tr", "max_new_tokens": 512}
    benches["longpara_tr_en"] = {"src": lp_tr, "ref": lp_en, "src_lang": "tr", "tgt_lang": "en", "max_new_tokens": 512}

    eamt = load_dataset("BILGEM-AI/EA-MT-Benchmark-1375", split="validation")
    eamt_src, eamt_ref, eamt_entities = [], [], []
    for r in eamt:
        eamt_src.append(str(r["source"]).strip())
        targets = r.get("targets") or []
        eamt_ref.append(str(targets[0]).strip() if targets else "")
        eamt_entities.append([str(e) for e in (r.get("target_entities") or [])])
    benches["eamt_en_tr"] = {
        "src": eamt_src,
        "ref": eamt_ref,
        "entities": eamt_entities,
        "src_lang": "en",
        "tgt_lang": "tr",
        "max_new_tokens": 192,
    }

    for k, v in benches.items():
        print(f"Loaded {k}: n={len(v['src'])}", flush=True)
    return benches


def compute_meta_accuracy(hyps: list[str], entities_list: list[list[str]]) -> dict:
    """Exact M-ETA entity match (case-insensitive substring match against any valid target entity variant)."""
    hits = 0
    total = 0
    for hyp, ents in zip(hyps, entities_list):
        if not ents:
            continue
        total += 1
        h_low = hyp.casefold()
        if any(e.casefold() in h_low for e in ents if e.strip()):
            hits += 1
    return {
        "m_eta_pct": round(100.0 * hits / max(1, total), 2),
        "m_eta_hits": hits,
        "m_eta_total": total,
    }


def compute_fidelity_diagnostics(srcs: list[str], refs: list[str], hyps: list[str]) -> dict:
    """Deterministic enterprise failure diagnostics: numbers, omission, chatter, repetition loops."""
    num_re = re.compile(r"\b\d+(?:[.,]\d+)*\b")
    chatter_re = re.compile(r"^(here is|translation:|çeviri:|not:|note:|sure,|türkçe çevirisi)", re.I)

    num_total = num_kept = 0
    omissions = overgens = loops = empties = 0

    for src, ref, hyp in zip(srcs, refs, hyps):
        h = hyp.strip()
        if not h:
            empties += 1
            omissions += 1
            continue

        # Numeric preservation (allowing EN '.' <-> TR ',' separator swap)
        src_nums = num_re.findall(src)
        for n in src_nums:
            num_total += 1
            variants = {n, n.replace(".", ","), n.replace(",", ".")}
            if any(v in h for v in variants):
                num_kept += 1

        ratio = len(h) / max(1, len(ref))
        if ratio < 0.55:
            omissions += 1
        if ratio > 1.80 or chatter_re.search(h):
            overgens += 1

        # 6-gram repetition loop check
        toks = h.casefold().split()
        if len(toks) >= 18:
            ngrams = Counter(tuple(toks[i : i + 6]) for i in range(len(toks) - 5))
            if ngrams and ngrams.most_common(1)[0][1] >= 3:
                loops += 1

    n = max(1, len(hyps))
    return {
        "numeric_preservation_pct": round(100.0 * num_kept / max(1, num_total), 2) if num_total else None,
        "numeric_tokens_checked": num_total,
        "severe_omission_pct": round(100.0 * omissions / n, 2),
        "overgen_or_chatter_pct": round(100.0 * overgens / n, 2),
        "repetition_loop_pct": round(100.0 * loops / n, 2),
        "empty_pct": round(100.0 * empties / n, 2),
    }


def score_lexical(refs: list[str], hyps: list[str]) -> dict:
    import sacrebleu

    chrf = sacrebleu.CHRF(word_order=2).corpus_score(hyps, [refs]).score
    bleu = sacrebleu.BLEU().corpus_score(hyps, [refs]).score
    return {"chrf_pp": round(float(chrf), 2), "bleu": round(float(bleu), 2)}


def translate_chat_model(model, tokenizer, kind: str, texts: list[str], tgt_lang: str, max_new_tokens: int, batch_size: int) -> tuple[list[str], float]:
    import torch

    tgt_name = "Turkish" if tgt_lang == "tr" else "English"
    prompts = []
    for s in texts:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": (
                    f"Translate the following segment into {tgt_name}, "
                    "without additional explanation.\n\n"
                    f"{s}"
                ),
            },
        ]
        if kind == "qwen3_chat":
            try:
                p = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                p = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            p = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    # Sort by length to minimize padding overhead, then unsort cleanly
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    hyps = [""] * len(prompts)

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    t0 = time.time()
    bs = batch_size
    pos = 0
    while pos < len(order):
        chunk_idx = order[pos : pos + bs]
        chunk_prompts = [prompts[i] for i in chunk_idx]
        try:
            enc = tokenizer(chunk_prompts, padding=True, truncation=True, max_length=2048, add_special_tokens=False, return_tensors="pt").to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for orig_i, txt in zip(chunk_idx, decoded):
                # Strip accidental think tags if any
                cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
                hyps[orig_i] = cleaned
            pos += len(chunk_idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    OOM -> retrying with batch_size={bs}", flush=True)

    return hyps, max(time.time() - t0, 1e-6)


def translate_nllb(model, tokenizer, texts: list[str], src_lang: str, tgt_lang: str, max_new_tokens: int, batch_size: int) -> tuple[list[str], float]:
    import torch

    lang_map = {"en": "eng_Latn", "tr": "tur_Latn"}
    tokenizer.src_lang = lang_map[src_lang]
    forced_bos = tokenizer.convert_tokens_to_ids(lang_map[tgt_lang])

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    hyps = [""] * len(texts)
    t0 = time.time()
    bs = batch_size
    pos = 0
    while pos < len(order):
        chunk_idx = order[pos : pos + bs]
        chunk_texts = [texts[i] for i in chunk_idx]
        try:
            enc = tokenizer(chunk_texts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                )
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for orig_i, txt in zip(chunk_idx, decoded):
                hyps[orig_i] = txt.strip()
            pos += len(chunk_idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    OOM -> retrying with batch_size={bs}", flush=True)

    return hyps, max(time.time() - t0, 1e-6)


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    full_bf16_27b = vram_gb >= 62.0
    print(f"GPU: {gpu_name} ({vram_gb} GB) | 27B_BF16={full_bf16_27b} | tf={transformers.__version__}", flush=True)

    benches = load_benchmarks()

    out = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "models": {},
    }
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    prune_hf_model_cache()

    # Stage 1: Generate translations + lexical + M-ETA + fidelity diagnostics per model
    for spec in MODEL_SPECS:
        mid = spec["id"]
        slug = spec["slug"]
        pred_file = OUT_DIR / f"preds_{slug}.json"

        if mid in out["models"] and out["models"][mid].get("gen_status") == "ok" and pred_file.exists():
            print(f"[Skip completed gen] {mid}", flush=True)
            continue

        print(f"\n=== Generating translations: {mid} ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            tokenizer = AutoTokenizer.from_pretrained(mid)
            if spec["kind"] == "nllb":
                dtype_label = "bfloat16"
                model = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            elif spec["is_27b"] and not full_bf16_27b:
                dtype_label = "4bit_nf4_dq"
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=qcfg, device_map="auto")
            else:
                dtype_label = "bfloat16"
                model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto")
            model.eval()
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.do_sample = False
                for k in ("temperature", "top_p", "top_k"):
                    if hasattr(model.generation_config, k):
                        setattr(model.generation_config, k, None)

            loaded_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
            print(f"  Loaded {mid} ({dtype_label}, {loaded_vram} GB)", flush=True)

            preds_all = json.loads(pred_file.read_text(encoding="utf-8")) if pred_file.exists() else {}
            splits_res = dict(out["models"].get(mid, {}).get("splits", {}))
            if spec["kind"] == "nllb":
                base_bs = 64
            elif spec["is_27b"]:
                base_bs = 48 if not full_bf16_27b else 32
            else:
                base_bs = 48

            for bname, bdata in benches.items():
                if bname in splits_res and bname in preds_all:
                    print(f"  [Skip split] {bname}", flush=True)
                    continue
                bs = max(8, base_bs // 3) if "longpara" in bname else base_bs
                if spec["kind"] == "nllb":
                    hyps, dt = translate_nllb(model, tokenizer, bdata["src"], bdata["src_lang"], bdata["tgt_lang"], bdata["max_new_tokens"], bs)
                else:
                    hyps, dt = translate_chat_model(model, tokenizer, spec["kind"], bdata["src"], bdata["tgt_lang"], bdata["max_new_tokens"], bs)
                preds_all[bname] = hyps
                lex = score_lexical(bdata["ref"], hyps)
                diag = compute_fidelity_diagnostics(bdata["src"], bdata["ref"], hyps)
                sp_res = {
                    "n": len(hyps),
                    "sent_per_sec": round(len(hyps) / dt, 2),
                    "elapsed_s": round(dt, 1),
                    **lex,
                    **diag,
                }
                if "entities" in bdata:
                    sp_res.update(compute_meta_accuracy(hyps, bdata["entities"]))
                splits_res[bname] = sp_res
                extra = f" | M-ETA={sp_res['m_eta_pct']:.2f}%" if "m_eta_pct" in sp_res else ""
                print(
                    f"  {bname:15s} | chrF++={sp_res['chrf_pp']:5.2f} | BLEU={sp_res['bleu']:5.2f}{extra} | "
                    f"num={sp_res['numeric_preservation_pct']}% | omit={sp_res['severe_omission_pct']}% | "
                    f"over={sp_res['overgen_or_chatter_pct']}% | {sp_res['sent_per_sec']} s/s",
                    flush=True,
                )
                # Checkpoint after every split so live progress is always visible and resumable
                pred_file.write_text(json.dumps(preds_all, ensure_ascii=False), encoding="utf-8")
                out["models"][mid] = {
                    "model": mid,
                    "slug": slug,
                    "dtype": dtype_label,
                    "loaded_vram_gb": loaded_vram,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                    "gen_status": "in_progress",
                    "splits": splits_res,
                }
                OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                upload_json(OUT_JSON, "bilge27b_translate_full_eval.json", tok)

            peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
            pred_file.write_text(json.dumps(preds_all, ensure_ascii=False), encoding="utf-8")
            out["models"][mid] = {
                "model": mid,
                "slug": slug,
                "dtype": dtype_label,
                "loaded_vram_gb": loaded_vram,
                "peak_vram_gb": peak_vram,
                "gen_status": "ok",
                "splits": splits_res,
            }
        except Exception as e:
            print(f"  ERROR on {mid}: {e}", flush=True)
            out["models"][mid] = {"model": mid, "slug": slug, "gen_status": "error", "error": str(e)}
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge27b_translate_full_eval.json", tok)

    # Stage 2: Neural COMET-DA scoring across ALL saved predictions (isolated venv to avoid transformers<5 conflict)
    print("\n=== Stage 2: Scoring all splits with Unbabel/wmt22-comet-da (isolated venv) ===", flush=True)
    try:
        benches_slim = {k: {"src": v["src"], "ref": v["ref"]} for k, v in benches.items()}
        benches_path = OUT_DIR / "benches_src_ref.json"
        benches_path.write_text(json.dumps(benches_slim, ensure_ascii=False), encoding="utf-8")
        pairs = [(s["slug"], s["id"]) for s in MODEL_SPECS]
        run_comet_in_isolated_venv(benches_path, OUT_DIR, OUT_JSON, pairs)
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        out["comet_status"] = "ok"
    except Exception as e:
        print(f"  COMET error: {e}", flush=True)
        out["comet_status"] = f"error: {e}"
    finally:
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        upload_json(OUT_JSON, "bilge27b_translate_full_eval.json", tok)

    print("\n=== TRACK 2 SUMMARY: BILGE-27B TRANSLATE FULL BIDIRECTIONAL AUDIT ===", flush=True)
    for spec in MODEL_SPECS:
        mid = spec["id"]
        m = out["models"].get(mid, {})
        if m.get("gen_status") != "ok":
            print(f"  {mid:38s} | err={m.get('error')}", flush=True)
            continue
        sp = m["splits"]
        print(
            f"  {mid:38s} ({m['dtype']}) | "
            f"FLORES EN->TR={sp['flores_en_tr'].get('comet_da','-')}/{sp['flores_en_tr']['chrf_pp']} | "
            f"TR->EN={sp['flores_tr_en'].get('comet_da','-')}/{sp['flores_tr_en']['chrf_pp']} | "
            f"NTREX EN->TR={sp['ntrex_en_tr'].get('comet_da','-')}/{sp['ntrex_en_tr']['chrf_pp']} | "
            f"TR->EN={sp['ntrex_tr_en'].get('comet_da','-')}/{sp['ntrex_tr_en']['chrf_pp']} | "
            f"EAMT M-ETA={sp['eamt_en_tr']['m_eta_pct']}% (COMET={sp['eamt_en_tr'].get('comet_da','-')}) | "
            f"LongEN->TR={sp['longpara_en_tr'].get('comet_da','-')}(num={sp['longpara_en_tr']['numeric_preservation_pct']}%)",
            flush=True,
        )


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
