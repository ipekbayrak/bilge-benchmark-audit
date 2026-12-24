#!/usr/bin/env python3
"""
Controlled BF16 vs 8-bit vs 4-bit (NF4) evaluation of BILGEM-AI/Bilge-gemma3-27b-translate
on the full BILGEM-AI/EA-MT-Benchmark-1375 (1,375 EN->TR entity-aware sentences).

Metrics (matching official SapienzaNLP/ea-mt-eval + BILGEM-AI model card):
  - M-ETA (Sapienza Entity-Aware Translation Accuracy, casefold mention match + per entity_type)
  - COMET-DA (Unbabel/wmt22-comet-da, max score across multiple references per instance)
  - chrF++ & BLEU (sacrebleu, multi-reference)
  - Peak VRAM (GB) and throughput (sentences/sec)
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_eamt"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ID = "BILGEM-AI/Bilge-gemma3-27b-translate"
DATASET_ID = "BILGEM-AI/EA-MT-Benchmark-1375"
BATCH_SIZE = int(os.environ.get("EAMT_BATCH_SIZE", "32"))
MAX_NEW_TOKENS = int(os.environ.get("EAMT_MAX_NEW_TOKENS", "160"))
LIMIT = int(os.environ.get("EAMT_LIMIT", "0"))  # 0 = full 1,375
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")


def upload_eamt_bundle(tok: str | None, tag: str = "eamt_27b_results.tar.gz") -> None:
    if not tok:
        return
    try:
        import tarfile
        from huggingface_hub import HfApi

        tar_path = OUT_DIR / tag
        with tarfile.open(tar_path, "w:gz") as tar:
            for p in sorted(OUT_DIR.glob("*.json")):
                tar.add(p, arcname=p.name)
            for p in sorted(OUT_DIR.glob("preds_*.jsonl")):
                tar.add(p, arcname=p.name)
        api = HfApi(token=tok)
        api.create_repo(repo_id=ARTIFACT_REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo=tag,
            repo_id=ARTIFACT_REPO,
            repo_type="dataset",
        )
        print(f"Uploaded {tag} to private HF dataset {ARTIFACT_REPO}", flush=True)
    except Exception as e:
        print(f"Artifact upload warning: {e}", flush=True)


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("bitsandbytes", "bitsandbytes>=0.45.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("datasets", "datasets>=3.0.0"),
        ("sacrebleu", "sacrebleu>=2.4.0"),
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


def ensure_comet() -> None:
    try:
        import comet  # noqa: F401
        return
    except ImportError:
        pass
    uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
    cmd = (
        ["uv", "pip", "install", "--system", "-q", "unbabel-comet>=2.2.0"]
        if uv.returncode == 0
        else [sys.executable, "-m", "pip", "install", "-q", "unbabel-comet>=2.2.0"]
    )
    print("Installing unbabel-comet after generation ...", flush=True)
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


def build_prompt(tokenizer, sentence: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": (
                "Translate the following segment into Turkish, "
                "without additional explanation.\n\n"
                f"{sentence}"
            ),
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )


def compute_meta(rows: list[dict], preds: dict[str, str]) -> dict:
    correct = 0
    total = 0
    by_type = defaultdict(lambda: {"correct": 0, "total": 0})
    per_id = {}
    for row in rows:
        rid = row["id"]
        mentions = {t["mention"] for t in row["targets"] if t.get("mention")}
        if not mentions:
            continue
        total += 1
        pred = preds.get(rid, "")
        pred_cf = pred.casefold()
        hit = any(m.casefold() in pred_cf for m in mentions)
        per_id[rid] = hit
        if hit:
            correct += 1
        for et in row.get("entity_types") or ["Unknown"]:
            by_type[et]["total"] += 1
            if hit:
                by_type[et]["correct"] += 1
    by_type_out = {
        k: {
            "correct": v["correct"],
            "total": v["total"],
            "accuracy_pct": round(100.0 * v["correct"] / v["total"], 2),
        }
        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]["total"])
    }
    return {
        "correct": correct,
        "total": total,
        "accuracy_pct": round(100.0 * correct / total, 2) if total else 0.0,
        "by_entity_type": by_type_out,
        "_per_id": per_id,
    }


def compute_sacrebleu(rows: list[dict], preds: dict[str, str]) -> dict:
    import sacrebleu

    hyps = [preds[r["id"]] for r in rows]
    max_refs = max(len(r["targets"]) for r in rows)
    ref_lists = []
    for k in range(max_refs):
        ref_k = []
        for r in rows:
            tlist = [t["translation"] for t in r["targets"]]
            ref_k.append(tlist[k] if k < len(tlist) else tlist[0])
        ref_lists.append(ref_k)
    chrf = sacrebleu.corpus_chrf(hyps, ref_lists, word_order=2)
    bleu = sacrebleu.corpus_bleu(hyps, ref_lists)
    return {
        "chrf_pp": round(float(chrf.score), 2),
        "bleu": round(float(bleu.score), 2),
    }


def generate_for_mode(mode: str, rows: list[dict], tokenizer) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    pred_file = OUT_DIR / f"preds_{mode}.jsonl"
    meta_file = OUT_DIR / f"meta_{mode}.json"
    if pred_file.exists() and meta_file.exists():
        loaded = {}
        for line in pred_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                loaded[obj["id"]] = obj["prediction"]
        if len(loaded) == len(rows):
            print(f"[{mode}] Reusing cached {len(loaded)} predictions from {pred_file}", flush=True)
            info = json.loads(meta_file.read_text(encoding="utf-8"))
            info["_preds"] = loaded
            return info

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.time()
    load_kwargs = {"device_map": "auto"}
    if mode == "bf16":
        load_kwargs["dtype"] = torch.bfloat16
    elif mode == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif mode == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"\n[{mode}] Loading {MODEL_ID} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    model.eval()
    load_s = round(time.time() - t_load0, 1)
    model_mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"[{mode}] Loaded in {load_s}s | allocated={model_mem_gb} GB", flush=True)

    # Build prompts and sort by length for minimal padding overhead
    prompts = [build_prompt(tokenizer, r["source"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))

    # Smoke parity check on first 2 items for BF16: unbatched vs batched
    parity_note = None
    if mode == "bf16":
        sample_p = [prompts[0], prompts[1]]
        unbatched = []
        for sp in sample_p:
            inp = tokenizer([sp], return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            unbatched.append(
                tokenizer.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            )
        inp_b = tokenizer(sample_p, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            out_b = model.generate(**inp_b, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        batched = [
            tokenizer.decode(out_b[i, inp_b["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            for i in range(2)
        ]
        parity_note = {"exact_match_2": unbatched == batched, "unbatched": unbatched, "batched": batched}
        print(f"[{mode}] Batch parity check (n=2): exact_match={parity_note['exact_match_2']}", flush=True)

    bs = BATCH_SIZE
    preds: dict[str, str] = {}
    t_gen0 = time.time()
    idx = 0
    while idx < len(order):
        chunk = order[idx : idx + bs]
        batch_prompts = [prompts[i] for i in chunk]
        try:
            inputs = tokenizer(
                batch_prompts,
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )
            gen_ids = outputs[:, in_len:]
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for orig_i, text in zip(chunk, decoded):
                preds[rows[orig_i]["id"]] = text.strip()
            idx += len(chunk)
            if idx % (bs * 10) == 0 or idx == len(order):
                el = time.time() - t_gen0
                print(
                    f"[{mode}] {idx}/{len(order)} ({el:.1f}s, {idx/max(el,1e-6):.2f} sent/s)",
                    flush=True,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 4:
                raise
            bs = max(4, bs // 2)
            print(f"[{mode}] OOM -> lowering batch_size to {bs}", flush=True)

    gen_s = round(time.time() - t_gen0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    with pred_file.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {"id": r["id"], "source": r["source"], "prediction": preds[r["id"]]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    info = {
        "mode": mode,
        "load_seconds": load_s,
        "gen_seconds": gen_s,
        "sentences_per_sec": round(len(rows) / max(gen_s, 1e-6), 2),
        "model_mem_gb": model_mem_gb,
        "peak_vram_gb": peak_vram_gb,
        "batch_size_final": bs,
        "parity_check": parity_note,
    }
    meta_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    info["_preds"] = preds
    return info


def compute_comet_all(rows: list[dict], preds_by_mode: dict[str, dict[str, str]]) -> dict[str, float]:
    import torch
    from comet import download_model, load_from_checkpoint

    gc.collect()
    torch.cuda.empty_cache()
    print("\nLoading Unbabel/wmt22-comet-da ...", flush=True)
    ckpt = download_model("Unbabel/wmt22-comet-da")
    comet_model = load_from_checkpoint(ckpt)

    out = {}
    for mode, preds in preds_by_mode.items():
        instances = []
        spans = {}
        cur = 0
        for r in rows:
            rid = r["id"]
            mt = preds[rid]
            for t in r["targets"]:
                instances.append({"src": r["source"], "ref": t["translation"], "mt": mt})
            spans[rid] = (cur, cur + len(r["targets"]))
            cur += len(r["targets"])
        res = comet_model.predict(instances, batch_size=64, gpus=1, progress_bar=False)
        scores = res.scores
        max_scores = [max(scores[a:b]) for a, b in spans.values()]
        sys_score = sum(max_scores) / len(max_scores)
        out[mode] = round(float(sys_score), 6)
        print(f"[COMET-DA wmt22] {mode}: {out[mode]:.6f} ({out[mode]*100:.2f})", flush=True)

    del comet_model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ensure_packages()
    setup_hf_token()

    import datasets
    import torch
    import transformers
    from transformers import AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB) | transformers={transformers.__version__}", flush=True)

    ds = datasets.load_dataset(DATASET_ID, split="validation")
    rows = list(ds)
    if LIMIT > 0:
        rows = rows[:LIMIT]
    print(f"Loaded {len(rows)} rows from {DATASET_ID}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    modes = ["bf16", "int8", "nf4"]
    if vram_gb < 58.0:
        print(f"WARNING: GPU VRAM ({vram_gb} GB) < 58 GB; BF16 27B may offload to CPU. Proceeding only if ALLOW_OFFLOAD=1, else skipping bf16.", flush=True)
        if os.environ.get("ALLOW_OFFLOAD", "0") != "1":
            modes = ["int8", "nf4"]

    mode_infos = {}
    preds_by_mode = {}
    tok = os.environ.get("HF_TOKEN")
    for m in modes:
        info = generate_for_mode(m, rows, tokenizer)
        preds_by_mode[m] = info.pop("_preds")
        mode_infos[m] = info
        upload_eamt_bundle(tok)

    # Compute M-ETA and sacreBLEU
    meta_per_id = {}
    for m in modes:
        m_res = compute_meta(rows, preds_by_mode[m])
        meta_per_id[m] = m_res.pop("_per_id")
        sb_res = compute_sacrebleu(rows, preds_by_mode[m])
        mode_infos[m]["m_eta"] = m_res
        mode_infos[m]["chrf_pp"] = sb_res["chrf_pp"]
        mode_infos[m]["bleu"] = sb_res["bleu"]

    # Agreement / regression analysis vs BF16 (when BF16 ran)
    diffs = {}
    if "bf16" in preds_by_mode:
        bf16_preds = preds_by_mode["bf16"]
        bf16_hits = meta_per_id["bf16"]
        for m in [x for x in modes if x != "bf16"]:
            exact_same = sum(1 for r in rows if preds_by_mode[m][r["id"]] == bf16_preds[r["id"]])
            bf16_win_m_lose = []
            bf16_lose_m_win = []
            for r in rows:
                rid = r["id"]
                if bf16_hits[rid] and not meta_per_id[m][rid]:
                    bf16_win_m_lose.append(
                        {
                            "id": rid,
                            "entity_types": r["entity_types"],
                            "source": r["source"],
                            "mentions": list({t["mention"] for t in r["targets"]}),
                            "bf16": bf16_preds[rid],
                            m: preds_by_mode[m][rid],
                        }
                    )
                elif not bf16_hits[rid] and meta_per_id[m][rid]:
                    bf16_lose_m_win.append(rid)
            diffs[m] = {
                "exact_string_agreement_with_bf16": exact_same,
                "exact_string_agreement_pct": round(100.0 * exact_same / len(rows), 2),
                "bf16_pass_quant_fail_count": len(bf16_win_m_lose),
                "bf16_fail_quant_pass_count": len(bf16_lose_m_win),
                "net_m_eta_delta_items": len(bf16_lose_m_win) - len(bf16_win_m_lose),
                "sample_regressions": bf16_win_m_lose[:8],
            }

    summary = {
        "model": MODEL_ID,
        "dataset": DATASET_ID,
        "n_items": len(rows),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "transformers_version": transformers.__version__,
        "modes": mode_infos,
        "vs_bf16": diffs,
    }
    out_path = OUT_DIR / "eamt_27b_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    upload_eamt_bundle(tok)

    # Compute COMET-DA (Unbabel/wmt22-comet-da, exact SapienzaNLP max-over-references)
    try:
        ensure_comet()
        comet_scores = compute_comet_all(rows, preds_by_mode)
        for m in modes:
            mode_infos[m]["comet_wmt22_da"] = comet_scores[m]
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        upload_eamt_bundle(tok)
    except Exception as e:
        print(f"COMET scoring warning: {e}", flush=True)

    print("\n=== EAMT 27B SUMMARY ===", flush=True)
    compact = {
        "gpu": gpu_name,
        "n_items": len(rows),
        "modes": {
            m: {
                "m_eta_pct": mode_infos[m]["m_eta"]["accuracy_pct"],
                "m_eta_correct": mode_infos[m]["m_eta"]["correct"],
                "comet_wmt22_da": mode_infos[m].get("comet_wmt22_da"),
                "chrf_pp": mode_infos[m]["chrf_pp"],
                "bleu": mode_infos[m]["bleu"],
                "peak_vram_gb": mode_infos[m]["peak_vram_gb"],
                "gen_seconds": mode_infos[m]["gen_seconds"],
                "sentences_per_sec": mode_infos[m]["sentences_per_sec"],
            }
            for m in modes
        },
        "vs_bf16": {
            m: {k: v for k, v in diffs[m].items() if k != "sample_regressions"}
            for m in diffs
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved full JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
