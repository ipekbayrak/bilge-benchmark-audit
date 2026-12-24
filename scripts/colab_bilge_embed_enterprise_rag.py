#!/usr/bin/env python3
"""
Track 1: Enterprise RAG Cost, Compression & Long-Context Retrieval Audit for BILGEM-AI/Bilge-embedding-1B.

Part 1 — Official MTEB Turkish Retrieval + Matryoshka Dimension Truncation & Quantization Matrix:
  Models (BF16):
    - BILGEM-AI/Bilge-embedding-1B (2048d, 131K ctx)
    - BAAI/bge-m3 (1024d, 8K ctx)
    - intfloat/multilingual-e5-large-instruct (1024d, 512 ctx)
    - Qwen/Qwen3-Embedding-0.6B (1024d, 32K ctx)
    - Qwen/Qwen3-Embedding-4B (2560d, 32K ctx)
  Datasets (4 MTEB Turkish Retrieval benchmarks):
    - TurkishRAGEval_Passages (mteb/turkish-rag-eval: 58 queries x 2,103 passages)
    - TurHistQuadRetrieval (mteb/TurHistQuadRetrieval)
    - BelebeleRetrieval_TR (mteb/belebele tur_Latn: 900 queries x unique passages)
    - XQuADRetrieval_TR (mteb/XQuADRetrieval tr)
  Compression tiers evaluated deterministically per model x dataset:
    - FP32 full & truncated dims (2048/2560, 1024, 512, 256, 128; L2-renormalized)
    - Scalar Int8 quantization (corpus-calibrated min/max per dim)
    - Binary 1-bit sign quantization (Hamming)
    - Binary-Top50 -> FP32 rescore hybrid (industry-standard Qdrant/pgvector pattern)

Part 2 — Controlled Long-Document Turkish Retrieval (512 -> 16,384 tokens):
  60 real Turkish QA pairs (TurHistQuadRetrieval) embedded at Start (10%), Middle (50%), End (90%)
  inside clean Turkish Wikipedia documents (BILGEM-AI/BILGE-Wiki-Tr-Plus) + 40 distractor long docs
  (100 long docs per length: 512, 1024, 2048, 4096, 8192, 16384 tokens).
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

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_embed_rag"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "bilge_embed_enterprise_rag.json"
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

LONG_LENGTHS = [512, 1024, 2048, 4096, 8192, 16384]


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


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def retrieval_metrics(scores: np.ndarray, q_ids: list[str], c_ids: list[str], qrels: dict[str, dict[str, float]]) -> dict:
    """Compute exact nDCG@10, MRR@10, Recall@10, Recall@1."""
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

        # DCG@10
        dcg = 0.0
        for rank, idx in enumerate(top_idx, start=1):
            rel = pos_indices.get(int(idx), 0.0)
            if rel > 0:
                dcg += (2.0**rel - 1.0) / math.log2(rank + 1)
        ideal_rels = sorted(pos_indices.values(), reverse=True)[:k_max]
        idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # MRR@10
        rr = 0.0
        for rank, idx in enumerate(top_idx, start=1):
            if int(idx) in pos_indices:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        # Recall@10 & Recall@1
        hits10 = sum(1 for idx in top_idx if int(idx) in pos_indices)
        r10s.append(hits10 / len(pos_indices))
        r1s.append(1.0 if int(top_idx[0]) in pos_indices else 0.0)

    return {
        "n_queries": len(ndcgs),
        "ndcg_at_10": round(100.0 * float(np.mean(ndcgs)), 2),
        "mrr_at_10": round(100.0 * float(np.mean(mrrs)), 2),
        "recall_at_10": round(100.0 * float(np.mean(r10s)), 2),
        "recall_at_1": round(100.0 * float(np.mean(r1s)), 2),
    }


def eval_compression_tiers(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    q_ids: list[str],
    c_ids: list[str],
    qrels: dict[str, dict[str, float]],
) -> dict:
    """Evaluate FP32/Matryoshka, Int8 scalar, Binary 1-bit, and Binary-Top50->FP32 rescore."""
    full_dim = q_emb.shape[1]
    dims = [full_dim] + [d for d in (1024, 512, 256, 128) if d < full_dim]
    tiers = {}

    for d in dims:
        q_d = l2_normalize(q_emb[:, :d].astype(np.float32))
        c_d = l2_normalize(c_emb[:, :d].astype(np.float32))

        # 1) FP32
        sc_fp32 = q_d @ c_d.T
        tiers[f"fp32_{d}d"] = {
            **retrieval_metrics(sc_fp32, q_ids, c_ids, qrels),
            "dim": d,
            "bytes_per_vec": d * 4,
            "gb_per_1m_vecs": round(d * 4 / 1e9, 3),
        }

        # 2) Scalar Int8 (corpus-calibrated per-dimension affine uint8 quantization)
        if d >= 256:
            c_min = c_d.min(axis=0, keepdims=True)
            c_max = c_d.max(axis=0, keepdims=True)
            scale = np.maximum(c_max - c_min, 1e-8)
            c_q = np.clip(np.round((c_d - c_min) / scale * 255.0), 0, 255).astype(np.uint8)
            c_deq = l2_normalize(c_q.astype(np.float32) / 255.0 * scale + c_min)
            sc_int8 = q_d @ c_deq.T
            tiers[f"int8_{d}d"] = {
                **retrieval_metrics(sc_int8, q_ids, c_ids, qrels),
                "dim": d,
                "bytes_per_vec": d,
                "gb_per_1m_vecs": round(d / 1e9, 3),
            }

        # 3) Binary 1-bit + 4) Binary-Top50 -> FP32 rescore
        if d >= 512:
            q_bin = np.where(q_d > 0.0, 1.0, -1.0).astype(np.float32)
            c_bin = np.where(c_d > 0.0, 1.0, -1.0).astype(np.float32)
            sc_bin = q_bin @ c_bin.T
            tiers[f"binary_{d}d"] = {
                **retrieval_metrics(sc_bin, q_ids, c_ids, qrels),
                "dim": d,
                "bytes_per_vec": d // 8,
                "gb_per_1m_vecs": round((d / 8) / 1e9, 3),
            }

            # Oversample top-50 by binary Hamming similarity, then rescore with exact FP32
            k_rescore = min(50, sc_bin.shape[1])
            sc_hybrid = np.full_like(sc_fp32, -1e9)
            for qi in range(sc_bin.shape[0]):
                cand = np.argpartition(-sc_bin[qi], k_rescore - 1)[:k_rescore]
                sc_hybrid[qi, cand] = sc_fp32[qi, cand]
            tiers[f"binary_top50_rescore_{d}d"] = {
                **retrieval_metrics(sc_hybrid, q_ids, c_ids, qrels),
                "dim": d,
                "bytes_per_vec_ram_index": d // 8,
                "gb_per_1m_vecs_ram_index": round((d / 8) / 1e9, 3),
            }

    return tiers


def load_turkish_retrieval_benchmarks() -> dict[str, dict]:
    from datasets import load_dataset

    benches = {}

    # 1) TurkishRAGEval Passages (58 queries x 2,103 passages)
    q_ds = load_dataset("mteb/turkish-rag-eval", "passages-queries", split="queries")
    c_ds = load_dataset("mteb/turkish-rag-eval", "passages-corpus", split="corpus")
    r_ds = load_dataset("mteb/turkish-rag-eval", "passages-qrels", split="test")
    qrels: dict[str, dict[str, float]] = {}
    for row in r_ds:
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])
    benches["TurkishRAGEval_Passages"] = {
        "q_ids": [str(r["_id"]) for r in q_ds],
        "q_texts": [str(r["text"]) for r in q_ds],
        "c_ids": [str(r["_id"]) for r in c_ds],
        "c_texts": [((str(r.get("title") or "").strip() + "\n" + str(r["text"])).strip()) for r in c_ds],
        "qrels": qrels,
    }

    # 2) TurHistQuadRetrieval
    q_ds = load_dataset("mteb/TurHistQuadRetrieval", "queries", split="test")
    c_ds = load_dataset("mteb/TurHistQuadRetrieval", "corpus", split="test")
    r_ds = load_dataset("mteb/TurHistQuadRetrieval", "qrels", split="test")
    qrels = {}
    for row in r_ds:
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])
    benches["TurHistQuadRetrieval"] = {
        "q_ids": [str(r["_id"]) for r in q_ds],
        "q_texts": [str(r["text"]) for r in q_ds],
        "c_ids": [str(r["_id"]) for r in c_ds],
        "c_texts": [((str(r.get("title") or "").strip() + "\n" + str(r["text"])).strip()) for r in c_ds],
        "qrels": qrels,
    }

    # 3) BelebeleRetrieval TR (900 queries x unique passages)
    b_ds = load_dataset("mteb/belebele", "tur_Latn", split="test")
    passage_to_id: dict[str, str] = {}
    c_ids, c_texts, q_ids, q_texts = [], [], [], []
    qrels = {}
    for i, r in enumerate(b_ds):
        p = str(r["flores_passage"]).strip()
        if p not in passage_to_id:
            cid = f"p_{len(passage_to_id)}"
            passage_to_id[p] = cid
            c_ids.append(cid)
            c_texts.append(p)
        qid = f"q_{i}"
        q_ids.append(qid)
        q_texts.append(str(r["question"]).strip())
        qrels[qid] = {passage_to_id[p]: 1.0}
    benches["BelebeleRetrieval_TR"] = {
        "q_ids": q_ids,
        "q_texts": q_texts,
        "c_ids": c_ids,
        "c_texts": c_texts,
        "qrels": qrels,
    }

    # 4) XQuADRetrieval TR
    q_ds = load_dataset("mteb/XQuADRetrieval", "tr-queries", split="validation")
    c_ds = load_dataset("mteb/XQuADRetrieval", "tr-corpus", split="validation")
    r_ds = load_dataset("mteb/XQuADRetrieval", "tr-qrels", split="validation")
    qrels = {}
    for row in r_ds:
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])
    benches["XQuADRetrieval_TR"] = {
        "q_ids": [str(r["id"]) for r in q_ds],
        "q_texts": [str(r["text"]) for r in q_ds],
        "c_ids": [str(r["id"]) for r in c_ds],
        "c_texts": [((str(r.get("title") or "").strip() + "\n" + str(r["text"])).strip()) for r in c_ds],
        "qrels": qrels,
    }

    for k, v in benches.items():
        print(f"Loaded {k}: {len(v['q_ids'])} queries x {len(v['c_ids'])} docs", flush=True)
    return benches


def build_long_context_benchmark(turhist_bench: dict) -> dict[int, dict]:
    """Build deterministic 100-doc long-context retrieval sets for 512..16384 tokens."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rng = random.Random(42)
    ref_tok = AutoTokenizer.from_pretrained("BILGEM-AI/Bilge-embedding-1B")

    # Select 60 clean queries with unique gold passages from TurHistQuadRetrieval
    cid_to_text = dict(zip(turhist_bench["c_ids"], turhist_bench["c_texts"]))
    pairs = []
    used_cids = set()
    for qid, qtxt in zip(turhist_bench["q_ids"], turhist_bench["q_texts"]):
        rel = turhist_bench["qrels"].get(qid, {})
        if not rel:
            continue
        cid = next(iter(rel.keys()))
        if cid in used_cids:
            continue
        ctxt = cid_to_text.get(cid, "").strip()
        if 80 <= len(ctxt) <= 900:
            used_cids.add(cid)
            pairs.append((qid, qtxt, ctxt))
        if len(pairs) >= 60:
            break

    # Stream Turkish Wikipedia articles for clean haystacks (avoiding overlap with needle texts)
    wiki_stream = load_dataset("BILGEM-AI/BILGE-Wiki-Tr-Plus", split="train", streaming=True)
    needle_snippets = [p[2][:60].lower() for p in pairs]
    wiki_docs = []
    for row in wiki_stream:
        txt = str(row.get("text") or "").strip()
        if len(txt) < 1200:
            continue
        low = txt.lower()
        if any(sn in low for sn in needle_snippets):
            continue
        wiki_docs.append(txt)
        if len(wiki_docs) >= 600:
            break
    rng.shuffle(wiki_docs)
    print(f"Long-context builder: {len(pairs)} needle pairs, {len(wiki_docs)} wiki haystacks", flush=True)

    # Pre-tokenize haystack paragraphs into one long pool for clean slicing
    haystack_chunks = [ref_tok.encode(d, add_special_tokens=False) for d in wiki_docs]

    long_sets = {}
    depths = ["start", "middle", "end"]
    for target_len in LONG_LENGTHS:
        q_ids, q_texts, c_ids, c_texts = [], [], [], []
        qrels: dict[str, dict[str, float]] = {}
        depth_by_qid: dict[str, str] = {}

        pool_ptr = 0

        def take_tokens(n_toks: int) -> list[int]:
            nonlocal pool_ptr
            buf: list[int] = []
            while len(buf) < n_toks:
                chunk = haystack_chunks[pool_ptr % len(haystack_chunks)]
                pool_ptr += 1
                buf.extend(chunk)
            return buf[:n_toks]

        # 60 needle documents (20 start, 20 middle, 20 end)
        for idx, (qid, qtxt, needle) in enumerate(pairs):
            depth = depths[idx % 3]
            n_ids = ref_tok.encode("\n\n" + needle + "\n\n", add_special_tokens=False)
            pad_budget = max(32, target_len - len(n_ids))
            if depth == "start":
                before = int(pad_budget * 0.10)
            elif depth == "middle":
                before = int(pad_budget * 0.50)
            else:
                before = int(pad_budget * 0.90)
            after = pad_budget - before
            doc_ids = take_tokens(before) + n_ids + take_tokens(after)
            doc_txt = ref_tok.decode(doc_ids, skip_special_tokens=True)

            cid = f"long_{target_len}_needle_{idx}"
            q_ids.append(qid)
            q_texts.append(qtxt)
            c_ids.append(cid)
            c_texts.append(doc_txt)
            qrels[qid] = {cid: 1.0}
            depth_by_qid[qid] = depth

        # 40 pure distractor long documents (total 100 long docs)
        for d_idx in range(40):
            doc_ids = take_tokens(target_len)
            doc_txt = ref_tok.decode(doc_ids, skip_special_tokens=True)
            c_ids.append(f"long_{target_len}_dist_{d_idx}")
            c_texts.append(doc_txt)

        long_sets[target_len] = {
            "q_ids": q_ids,
            "q_texts": q_texts,
            "c_ids": c_ids,
            "c_texts": c_texts,
            "qrels": qrels,
            "depth_by_qid": depth_by_qid,
        }
    return long_sets


def load_st_model(spec: dict):
    import torch
    from sentence_transformers import SentenceTransformer

    mid = spec["id"]
    kwargs = {"torch_dtype": torch.bfloat16}
    try:
        model = SentenceTransformer(mid, model_kwargs=kwargs, device="cuda")
    except TypeError:
        model = SentenceTransformer(mid, device="cuda")
        model.to(dtype=torch.bfloat16)
    model.eval()
    return model


def encode_texts(model, texts: list[str], prefix: str, batch_size: int, prompt_name: str | None = None) -> tuple[np.ndarray, float]:
    import torch

    bs = batch_size
    while True:
        try:
            torch.cuda.empty_cache()
            t0 = time.time()
            if prompt_name is not None:
                emb = model.encode(
                    texts,
                    prompt_name=prompt_name,
                    batch_size=bs,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            else:
                inp = [prefix + t for t in texts] if prefix else texts
                emb = model.encode(
                    inp,
                    batch_size=bs,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            dt = max(time.time() - t0, 1e-6)
            return np.asarray(emb, dtype=np.float32), dt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    OOM -> retrying with batch_size={bs}", flush=True)


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()

    import torch
    import transformers
    import sentence_transformers

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU: {gpu_name} ({vram_gb} GB) | tf={transformers.__version__} | st={sentence_transformers.__version__}", flush=True)

    benches = load_turkish_retrieval_benchmarks()
    long_sets = build_long_context_benchmark(benches["TurHistQuadRetrieval"])

    out = {
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": "bfloat16",
        "part1_compression": {},
        "part2_long_context": {},
    }
    if OUT_JSON.exists():
        out = json.loads(OUT_JSON.read_text(encoding="utf-8"))

    prune_hf_model_cache()

    for spec in MODEL_SPECS:
        mid = spec["id"]
        done_p1 = mid in out["part1_compression"] and out["part1_compression"][mid].get("status") == "ok"
        done_p2 = mid in out["part2_long_context"] and out["part2_long_context"][mid].get("status") == "ok"
        if done_p1 and done_p2:
            print(f"[Skip completed] {mid}", flush=True)
            continue

        print(f"\n=== Evaluating {mid} (max_ctx={spec['max_ctx']}) ===", flush=True)
        model = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = load_st_model(spec)
            loaded_vram = round(torch.cuda.memory_allocated() / (1024**3), 2)
            dim = model.get_sentence_embedding_dimension()
            print(f"  Loaded {mid}: dim={dim}, loaded_vram={loaded_vram} GB", flush=True)

            # Part 1: 4 Turkish MTEB Retrieval benchmarks + Compression/Matryoshka Matrix
            if not done_p1:
                model.max_seq_length = min(2048, spec["max_ctx"])
                p1_entry = {
                    "model": mid,
                    "dim": dim,
                    "max_ctx": spec["max_ctx"],
                    "loaded_vram_gb": loaded_vram,
                    "datasets": {},
                }
                base_bs = 32 if "4B" not in mid else 16
                for bname, bdata in benches.items():
                    torch.cuda.reset_peak_memory_stats()
                    q_emb, q_dt = encode_texts(
                        model,
                        bdata["q_texts"],
                        spec["query_prefix"],
                        batch_size=base_bs,
                        prompt_name=spec["use_prompt_name"],
                    )
                    c_emb, c_dt = encode_texts(
                        model,
                        bdata["c_texts"],
                        spec["doc_prefix"],
                        batch_size=base_bs,
                        prompt_name=None,
                    )
                    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                    tiers = eval_compression_tiers(q_emb, c_emb, bdata["q_ids"], bdata["c_ids"], bdata["qrels"])
                    p1_entry["datasets"][bname] = {
                        "n_queries": len(bdata["q_ids"]),
                        "n_docs": len(bdata["c_ids"]),
                        "docs_per_sec": round(len(bdata["c_ids"]) / c_dt, 1),
                        "encode_sec": round(q_dt + c_dt, 2),
                        "peak_vram_gb": peak_vram,
                        "tiers": tiers,
                    }
                    full_key = f"fp32_{dim}d"
                    i8_key = f"int8_{dim}d"
                    b_key = f"binary_{dim}d"
                    br_key = f"binary_top50_rescore_{dim}d"
                    print(
                        f"  [P1] {bname:24s} | fp32={tiers[full_key]['ndcg_at_10']:.2f} | "
                        f"512d={tiers.get('fp32_512d', {}).get('ndcg_at_10', 0):.2f} | "
                        f"256d={tiers.get('fp32_256d', {}).get('ndcg_at_10', 0):.2f} | "
                        f"int8={tiers[i8_key]['ndcg_at_10']:.2f} | bin={tiers[b_key]['ndcg_at_10']:.2f} | "
                        f"bin+rescore={tiers[br_key]['ndcg_at_10']:.2f} | {p1_entry['datasets'][bname]['docs_per_sec']} doc/s",
                        flush=True,
                    )

                # Macro mean across all 4 datasets for every common tier
                tier_names = list(next(iter(p1_entry["datasets"].values()))["tiers"].keys())
                p1_entry["macro_mean_4datasets"] = {}
                for tname in tier_names:
                    vals = [p1_entry["datasets"][b]["tiers"][tname] for b in benches]
                    p1_entry["macro_mean_4datasets"][tname] = {
                        "ndcg_at_10": round(float(np.mean([v["ndcg_at_10"] for v in vals])), 2),
                        "mrr_at_10": round(float(np.mean([v["mrr_at_10"] for v in vals])), 2),
                        "recall_at_10": round(float(np.mean([v["recall_at_10"] for v in vals])), 2),
                        "recall_at_1": round(float(np.mean([v["recall_at_1"] for v in vals])), 2),
                        "gb_per_1m_vecs": vals[0].get("gb_per_1m_vecs", vals[0].get("gb_per_1m_vecs_ram_index")),
                    }
                p1_entry["status"] = "ok"
                out["part1_compression"][mid] = p1_entry
                OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                upload_json(OUT_JSON, "bilge_embed_enterprise_rag.json", tok)

            # Part 2: Long-Context Turkish Document Retrieval (512 -> 16384 tokens)
            if not done_p2:
                p2_entry = {"model": mid, "max_ctx": spec["max_ctx"], "lengths": {}}
                bs_map = {512: 16, 1024: 8, 2048: 4, 4096: 2, 8192: 1, 16384: 1}
                for target_len in LONG_LENGTHS:
                    eff_len = min(target_len, spec["max_ctx"])
                    model.max_seq_length = eff_len
                    ldata = long_sets[target_len]
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                    q_emb, _ = encode_texts(
                        model,
                        ldata["q_texts"],
                        spec["query_prefix"],
                        batch_size=16,
                        prompt_name=spec["use_prompt_name"],
                    )
                    c_emb, c_dt = encode_texts(
                        model,
                        ldata["c_texts"],
                        spec["doc_prefix"],
                        batch_size=bs_map[target_len] if "4B" not in mid else max(1, bs_map[target_len] // 2),
                        prompt_name=None,
                    )
                    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                    sc = q_emb @ c_emb.T
                    overall = retrieval_metrics(sc, ldata["q_ids"], ldata["c_ids"], ldata["qrels"])

                    # Breakdown by needle depth (start / middle / end)
                    by_depth = {}
                    for dp in ("start", "middle", "end"):
                        sub_idx = [i for i, qid in enumerate(ldata["q_ids"]) if ldata["depth_by_qid"][qid] == dp]
                        sub_qids = [ldata["q_ids"][i] for i in sub_idx]
                        by_depth[dp] = retrieval_metrics(sc[sub_idx], sub_qids, ldata["c_ids"], ldata["qrels"])

                    p2_entry["lengths"][str(target_len)] = {
                        "effective_max_seq_len": eff_len,
                        "truncated": target_len > spec["max_ctx"],
                        "docs_per_sec": round(len(ldata["c_ids"]) / c_dt, 2),
                        "peak_vram_gb": peak_vram,
                        "overall": overall,
                        "by_depth": by_depth,
                    }
                    print(
                        f"  [P2] len={target_len:5d} (eff={eff_len:5d}) | nDCG@10={overall['ndcg_at_10']:6.2f} | "
                        f"R@1={overall['recall_at_1']:6.2f} | "
                        f"start/mid/end R@1={by_depth['start']['recall_at_1']:.0f}/{by_depth['middle']['recall_at_1']:.0f}/{by_depth['end']['recall_at_1']:.0f} | "
                        f"{p2_entry['lengths'][str(target_len)]['docs_per_sec']} doc/s | VRAM={peak_vram}GB",
                        flush=True,
                    )
                p2_entry["status"] = "ok"
                out["part2_long_context"][mid] = p2_entry
                OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                upload_json(OUT_JSON, "bilge_embed_enterprise_rag.json", tok)

        except Exception as e:
            print(f"  ERROR on {mid}: {e}", flush=True)
            out["part1_compression"].setdefault(mid, {"status": "error", "error": str(e)})
            out["part2_long_context"].setdefault(mid, {"status": "error", "error": str(e)})
            OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            upload_json(OUT_JSON, "bilge_embed_enterprise_rag.json", tok)
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
            prune_hf_model_cache()

    print("\n=== TRACK 1 SUMMARY: BILGE-EMBEDDING-1B ENTERPRISE RAG ===", flush=True)
    for spec in MODEL_SPECS:
        mid = spec["id"]
        p1 = out["part1_compression"].get(mid, {})
        if p1.get("status") == "ok":
            m = p1["macro_mean_4datasets"]
            d = p1["dim"]
            print(
                f"  P1 {mid:40s} | full({d}d)={m[f'fp32_{d}d']['ndcg_at_10']:.2f} | "
                f"512d={m.get('fp32_512d',{}).get('ndcg_at_10',0):.2f} | "
                f"256d={m.get('fp32_256d',{}).get('ndcg_at_10',0):.2f} | "
                f"int8={m[f'int8_{d}d']['ndcg_at_10']:.2f} | "
                f"bin={m[f'binary_{d}d']['ndcg_at_10']:.2f} | "
                f"bin+rescore={m[f'binary_top50_rescore_{d}d']['ndcg_at_10']:.2f}",
                flush=True,
            )
    for spec in MODEL_SPECS:
        mid = spec["id"]
        p2 = out["part2_long_context"].get(mid, {})
        if p2.get("status") == "ok":
            row = " | ".join(
                f"{L}:{p2['lengths'][str(L)]['overall']['ndcg_at_10']:.1f}"
                for L in LONG_LENGTHS
            )
            print(f"  P2 {mid:40s} | nDCG@10 -> {row}", flush=True)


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
