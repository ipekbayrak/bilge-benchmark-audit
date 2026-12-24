#!/usr/bin/env python3
"""
Clean High-Signal Long-Document Turkish Retrieval Benchmark (unpadded -> 512 -> 16,384 tokens)
using self-contained Belebele Turkish passages (baseline nDCG@10 ~88-95%) embedded at
Start (10%), Middle (50%), End (90%) inside Turkish Wikipedia haystacks (BILGE-Wiki-Tr-Plus).
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_embed_longctx"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge_embed_longctx_v2.json"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")

MODEL_SPECS = [
    {
        "id": "BILGEM-AI/Bilge-embedding-1B",
        "max_ctx": 16384,
        "query_prefix": "Instruct: Verilen sorguya göre ilgili belgeleri getir.\nQuery: ",
        "doc_prefix": "",
        "use_prompt_name": "query",
    },
    {
        "id": "BAAI/bge-m3",
        "max_ctx": 8192,
        "query_prefix": "",
        "doc_prefix": "",
        "use_prompt_name": None,
    },
    {
        "id": "intfloat/multilingual-e5-large-instruct",
        "max_ctx": 512,
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "doc_prefix": "",
        "use_prompt_name": None,
    },
    {
        "id": "Qwen/Qwen3-Embedding-0.6B",
        "max_ctx": 16384,
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "doc_prefix": "",
        "use_prompt_name": None,
    },
    {
        "id": "Qwen/Qwen3-Embedding-4B",
        "max_ctx": 16384,
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "doc_prefix": "",
        "use_prompt_name": None,
    },
]

LENGTHS = [0, 512, 1024, 2048, 4096, 8192, 16384]  # 0 = unpadded baseline (~100-150 tokens)


def ensure_packages() -> None:
    need = []
    for mod, pkg in [
        ("transformers", "transformers>=5.0.0"),
        ("sentence_transformers", "sentence-transformers>=3.4.0"),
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
    if hub.exists():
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


def retrieval_metrics(scores: np.ndarray, q_ids: list[str], c_ids: list[str], qrels: dict[str, dict[str, float]]) -> dict:
    cid_to_idx = {cid: i for i, cid in enumerate(c_ids)}
    ndcgs, mrrs, r10s, r1s = [], [], [], []
    k_max = min(10, scores.shape[1])
    for qi, qid in enumerate(q_ids):
        rel_map = qrels.get(qid, {})
        pos_indices = {cid_to_idx[cid]: float(sc) for cid, sc in rel_map.items() if cid in cid_to_idx and float(sc) > 0}
        if not pos_indices:
            continue
        row = scores[qi]
        top_idx = np.argpartition(-row, k_max - 1)[:k_max]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        dcg = sum((2.0**pos_indices[int(idx)] - 1.0) / math.log2(rank + 1) for rank, idx in enumerate(top_idx, 1) if int(idx) in pos_indices)
        ideal = sorted(pos_indices.values(), reverse=True)[:k_max]
        idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal, 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        rr = 0.0
        for rank, idx in enumerate(top_idx, 1):
            if int(idx) in pos_indices:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        r10s.append(sum(1 for idx in top_idx if int(idx) in pos_indices) / len(pos_indices))
        r1s.append(1.0 if int(top_idx[0]) in pos_indices else 0.0)
    return {
        "n_queries": len(ndcgs),
        "ndcg_at_10": round(100.0 * float(np.mean(ndcgs)), 2),
        "mrr_at_10": round(100.0 * float(np.mean(mrrs)), 2),
        "recall_at_10": round(100.0 * float(np.mean(r10s)), 2),
        "recall_at_1": round(100.0 * float(np.mean(r1s)), 2),
    }


def build_belebele_long_sets() -> dict[int, dict]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rng = random.Random(42)
    ref_tok = AutoTokenizer.from_pretrained("BILGEM-AI/Bilge-embedding-1B")

    b_ds = load_dataset("mteb/belebele", "tur_Latn", split="test")
    pairs = []
    seen_p = set()
    for i, r in enumerate(b_ds):
        p = str(r["flores_passage"]).strip()
        q = str(r["question"]).strip()
        if p in seen_p or len(p) < 200:
            continue
        seen_p.add(p)
        pairs.append((f"bq_{i}", q, p))
        if len(pairs) >= 60:
            break

    wiki_stream = load_dataset("BILGEM-AI/BILGE-Wiki-Tr-Plus", split="train", streaming=True)
    snips = [p[2][:50].lower() for p in pairs]
    wiki_docs = []
    for r in wiki_stream:
        txt = str(r.get("text") or "").strip()
        if len(txt) < 1200:
            continue
        low = txt.lower()
        if any(s in low for s in snips):
            continue
        wiki_docs.append(txt)
        if len(wiki_docs) >= 600:
            break
    rng.shuffle(wiki_docs)
    haystack_chunks = [ref_tok.encode(d, add_special_tokens=False) for d in wiki_docs]

    depths = ["start", "middle", "end"]
    sets = {}
    for target_len in LENGTHS:
        q_ids, q_texts, c_ids, c_texts = [], [], [], []
        qrels: dict[str, dict[str, float]] = {}
        depth_by_qid: dict[str, str] = {}
        pool_ptr = 0

        def take_tokens(n_toks: int) -> list[int]:
            nonlocal pool_ptr
            buf: list[int] = []
            while len(buf) < n_toks:
                buf.extend(haystack_chunks[pool_ptr % len(haystack_chunks)])
                pool_ptr += 1
            return buf[:n_toks]

        for idx, (qid, qtxt, needle) in enumerate(pairs):
            depth = depths[idx % 3]
            if target_len == 0:
                doc_txt = needle
            else:
                n_ids = ref_tok.encode("\n\n" + needle + "\n\n", add_special_tokens=False)
                pad_budget = max(32, target_len - len(n_ids))
                before = int(pad_budget * (0.10 if depth == "start" else 0.50 if depth == "middle" else 0.90))
                after = pad_budget - before
                doc_txt = ref_tok.decode(take_tokens(before) + n_ids + take_tokens(after), skip_special_tokens=True)

            cid = f"doc_{target_len}_needle_{idx}"
            q_ids.append(qid)
            q_texts.append(qtxt)
            c_ids.append(cid)
            c_texts.append(doc_txt)
            qrels[qid] = {cid: 1.0}
            depth_by_qid[qid] = depth

        for d_idx in range(40):
            dist_len = 150 if target_len == 0 else target_len
            c_ids.append(f"doc_{target_len}_dist_{d_idx}")
            c_texts.append(ref_tok.decode(take_tokens(dist_len), skip_special_tokens=True))

        sets[target_len] = {
            "q_ids": q_ids,
            "q_texts": q_texts,
            "c_ids": c_ids,
            "c_texts": c_texts,
            "qrels": qrels,
            "depth_by_qid": depth_by_qid,
        }
    return sets


def load_st_model(spec: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    try:
        m = SentenceTransformer(spec["id"], model_kwargs={"torch_dtype": torch.bfloat16}, device="cuda")
    except TypeError:
        m = SentenceTransformer(spec["id"], device="cuda")
        m.to(dtype=torch.bfloat16)
    m.eval()
    return m


def encode_texts(model, texts: list[str], prefix: str, batch_size: int, prompt_name: str | None = None) -> tuple[np.ndarray, float]:
    import torch

    bs = batch_size
    while True:
        try:
            torch.cuda.empty_cache()
            t0 = time.time()
            if prompt_name is not None:
                emb = model.encode(texts, prompt_name=prompt_name, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
            else:
                inp = [prefix + t for t in texts] if prefix else texts
                emb = model.encode(inp, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(emb, dtype=np.float32), max(time.time() - t0, 1e-6)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()
    import torch

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB)", flush=True)

    sets = build_belebele_long_sets()
    out = {"gpu": gpu_name, "vram_gb": vram_gb, "benchmark": "Belebele_TR_Needle_in_Wiki_Haystack_100docs", "models": {}}
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    prune_hf_model_cache()
    bs_map = {0: 32, 512: 16, 1024: 8, 2048: 4, 4096: 2, 8192: 1, 16384: 1}

    for spec in MODEL_SPECS:
        mid = spec["id"]
        if mid in out["models"] and out["models"][mid].get("status") == "ok":
            print(f"[Skip] {mid}", flush=True)
            continue
        print(f"\n=== Long-Context Belebele Needle Retrieval: {mid} ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            model = load_st_model(spec)
            entry = {"model": mid, "max_ctx": spec["max_ctx"], "lengths": {}}
            for L in LENGTHS:
                eff = min(512 if L == 0 else L, spec["max_ctx"])
                model.max_seq_length = eff
                ldata = sets[L]
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                q_emb, _ = encode_texts(model, ldata["q_texts"], spec["query_prefix"], 16, spec["use_prompt_name"])
                c_emb, c_dt = encode_texts(model, ldata["c_texts"], spec["doc_prefix"], bs_map[L] if "4B" not in mid else max(1, bs_map[L] // 2), None)
                peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                sc = q_emb @ c_emb.T
                overall = retrieval_metrics(sc, ldata["q_ids"], ldata["c_ids"], ldata["qrels"])
                by_depth = {}
                for dp in ("start", "middle", "end"):
                    sidx = [i for i, qid in enumerate(ldata["q_ids"]) if ldata["depth_by_qid"][qid] == dp]
                    sqids = [ldata["q_ids"][i] for i in sidx]
                    by_depth[dp] = retrieval_metrics(sc[sidx], sqids, ldata["c_ids"], ldata["qrels"])
                key = "unpadded" if L == 0 else str(L)
                entry["lengths"][key] = {
                    "effective_max_seq_len": eff,
                    "truncated": L > spec["max_ctx"],
                    "docs_per_sec": round(len(ldata["c_ids"]) / c_dt, 2),
                    "peak_vram_gb": peak_vram,
                    "overall": overall,
                    "by_depth": by_depth,
                }
                print(
                    f"  len={key:8s} (eff={eff:5d}) | nDCG@10={overall['ndcg_at_10']:6.2f} | R@1={overall['recall_at_1']:6.2f} | "
                    f"S/M/E R@1={by_depth['start']['recall_at_1']:.0f}/{by_depth['middle']['recall_at_1']:.0f}/{by_depth['end']['recall_at_1']:.0f} | "
                    f"{entry['lengths'][key]['docs_per_sec']} doc/s",
                    flush=True,
                )
            entry["status"] = "ok"
            out["models"][mid] = entry
        except Exception as e:
            print(f"  ERROR on {mid}: {e}", flush=True)
            out["models"][mid] = {"status": "error", "error": str(e)}
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge_embed_longctx_v2.json", tok)

    print("\n=== LONG-CONTEXT BELEBELE SUMMARY ===", flush=True)
    for spec in MODEL_SPECS:
        mid = spec["id"]
        m = out["models"].get(mid, {})
        if m.get("status") == "ok":
            row = " | ".join(f"{k}:{m['lengths'][k]['overall']['ndcg_at_10']:.1f}" for k in ["unpadded", "512", "1024", "2048", "4096", "8192", "16384"])
            print(f"  {mid:40s} | nDCG@10 -> {row}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if os.environ.get("AUTO_UNASSIGN") == "1":
            try:
                from google.colab import runtime  # type: ignore

                runtime.unassign()
            except Exception:
                pass
