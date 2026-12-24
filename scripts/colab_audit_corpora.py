#!/usr/bin/env python3
"""
Full-scale contamination & synthetic data quality audit across all 5 open
BILGEM-AI pre-training/training datasets (~4.1M documents):
  1. BILGEM-AI/Bilge-Tiny-MathQs       (310 rows)
  2. BILGEM-AI/BILGE-Wiki-Tr-Plus      (618,557 rows)
  3. BILGEM-AI/BILGE-Synthetic-Math    (1,299,927 rows)
  4. BILGEM-AI/BILGE-Synthetic-Stories (1,293,368 rows)
  5. BILGEM-AI/BILGE-Synthetic-Web     (893,729 rows)

Checks:
  A. Benchmark contamination (10-word normalized n-gram + exact overlap ratio
     against all 5 official BILGEM-AI evaluation splits: GSM8K-TR test,
     ARC-Challenge-TR test, Hellaswag-TR val, PIQA-TR val, EA-MT-1375 val).
  B. High-severity synthetic corpus defects:
     - CJK / Han character leakage (>= 5 chars)
     - Cyrillic script leakage (>= 10 chars)
     - Arabic script leakage (>= 15 chars)
     - Leaked reasoning/chat wrappers (<think>, "As an AI", "Bir yapay zeka olarak", etc.)
     - Degenerative repetition loops (same 80+ char chunk repeated >= 5x)
     - Exact normalized document duplicates within each dataset
     - Empty / ultra-short broken documents (< 30 chars)
  C. Bilge-Tiny-MathQs (all 310 rows): solution/answer alignment and duplicates.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/tmp/bilge_corpus_audit_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensure pyarrow + huggingface_hub are available
for mod, pkg in [("pyarrow", "pyarrow"), ("huggingface_hub", "huggingface_hub")]:
    try:
        __import__(mod)
    except ImportError:
        uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
        cmd = ["uv", "pip", "install", "--system", "-q", pkg] if uv.returncode == 0 else [sys.executable, "-m", "pip", "install", "-q", pkg]
        subprocess.run(cmd, check=True)

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# Regexes for high-severity defects (high precision)
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[0-9a-zA-ZçğıöşüÇĞİÖŞÜ]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
CHAT_WRAPPER_RE = re.compile(
    r"(?i)(?:^|\n)\s*(?:as an ai\b|i am an ai\b|sure,?\s+here(?:'s| is)\b|here is (?:the|a)\b|"
    r"bir yapay zeka(?: dili)? modeli olarak\b|elbette,?\s+işte\b|tabii,?\s+işte\b|işte istediğiniz\b)"
)
HELLASWAG_MARKER_RE = re.compile(r"\[(?:başlık|bölüm|adım)\]\s*")
NUMBER_TAIL_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def norm_words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def load_json_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "bilge-corpus-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode("utf-8")
    if url.endswith(".jsonl"):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    d = json.loads(raw)
    if isinstance(d, dict) and "data" in d:
        return d["data"]
    return d


def build_benchmark_index(ngram_n: int = 10):
    """Build exact 10-word fingerprint index for all 5 official BILGEM-AI benchmarks."""
    print("[1/4] Loading all 5 official BILGEM-AI evaluation splits for contamination index...")
    sources = [
        ("GSM8K-TR:test:tr", "https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/resolve/main/test_translated.json", lambda r, i: (f"gsm8k_test_{i}", r.get("question translated", ""))),
        ("GSM8K-TR:test:en", "https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/resolve/main/test_translated.json", lambda r, i: (f"gsm8k_test_en_{i}", r.get("question", ""))),
        ("ARC-Challenge-TR:test:tr", "https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/resolve/main/ARC-Challenge-TR.json", lambda r, i: (r.get("id", f"arc_{i}"), r.get("question translated", ""))),
        ("ARC-Challenge-TR:test:en", "https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/resolve/main/ARC-Challenge-TR.json", lambda r, i: (r.get("id", f"arc_en_{i}"), r.get("question", ""))),
        ("Hellaswag-TR:val:q", "https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/resolve/main/HellaSwag-TR.json", lambda r, i: (r.get("id", f"hs_{i}"), HELLASWAG_MARKER_RE.sub("", r.get("question", "")))),
        ("Hellaswag-TR:val:gold", "https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/resolve/main/HellaSwag-TR.json", lambda r, i: (r.get("id", f"hs_g_{i}"), r.get("answer_text", ""))),
        ("PIQA-TR:val:tr", "https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/resolve/main/data/validation.jsonl", lambda r, i: (f"piqa_val_{i}", f"{r.get('goal_tr', '')} {r.get('sol1_tr' if str(r.get('label')) == '0' else 'sol2_tr', '')}")),
        ("EA-MT-1375:val:en", "https://huggingface.co/datasets/BILGEM-AI/EA-MT-Benchmark-1375/resolve/main/tr_TR.jsonl", lambda r, i: (r.get("id", f"eamt_{i}"), r.get("source", ""))),
    ]

    cache_url = {}
    items = {}  # key -> (bench_name, item_id, words_list, raw_text)
    ngram_to_items: dict[str, list[str]] = defaultdict(list)

    for bench_name, url, extractor in sources:
        if url not in cache_url:
            cache_url[url] = load_json_url(url)
        rows = cache_url[url]
        indexed = 0
        for i, r in enumerate(rows):
            item_id, text = extractor(r, i)
            words = norm_words(text)
            if len(words) < ngram_n:
                continue
            uid = f"{bench_name}::{item_id}"
            items[uid] = (bench_name, item_id, words, text[:240])
            # Index up to 6 spread n-grams per benchmark question (keeps memory compact, high recall)
            max_start = len(words) - ngram_n
            if max_start <= 5:
                starts = range(max_start + 1)
            else:
                step = max(1, max_start // 5)
                starts = list(range(0, max_start + 1, step))
                if max_start not in starts:
                    starts.append(max_start)
            for s in starts:
                ng = " ".join(words[s : s + ngram_n])
                ngram_to_items[ng].append(uid)
            indexed += 1
        print(f"  indexed {bench_name}: {indexed}/{len(rows)} items (>= {ngram_n} words)")

    print(f"  Total indexed items: {len(items)} | unique {ngram_n}-grams: {len(ngram_to_items)}")
    return items, ngram_to_items, ngram_n


def has_repetition_loop(text: str) -> tuple[bool, str]:
    """Detect genuine degenerative repetition loops: >= 80-char chunk repeated >= 5x."""
    if len(text) < 500:
        return False, ""
    # Fast check on lines/paragraphs first
    chunks = [WS_RE.sub(" ", c.strip()) for c in re.split(r"[\n.!?]+", text) if len(c.strip()) >= 80]
    if chunks:
        cnt = Counter(chunks)
        top_chunk, top_n = cnt.most_common(1)[0]
        if top_n >= 5:
            return True, f"({top_n}x) {top_chunk[:120]}"
    # Also check fixed-stride 100-char window for unpunctuated loops
    step = 100
    if len(text) >= 1000:
        wins = Counter(text[i : i + 100] for i in range(0, min(len(text), 20000) - 100, step))
        top_w, top_wn = wins.most_common(1)[0]
        if top_wn >= 6 and len(set(top_w.strip())) >= 8:
            return True, f"({top_wn}x window) {top_w[:100]}"
    return False, ""


def audit_tiny_mathqs():
    print("\n[2/4] Auditing BILGEM-AI/Bilge-Tiny-MathQs (all 310 rows)...")
    rows = load_json_url("https://huggingface.co/datasets/BILGEM-AI/Bilge-Tiny-MathQs/resolve/main/bilge-tiny-mathqs.jsonl")
    seen_probs = {}
    dups = []
    empty_fields = []
    ans_mismatch = []
    cjk_hits = []
    for i, r in enumerate(rows):
        prob = "" if r.get("problem") is None else str(r.get("problem")).strip()
        sol = "" if r.get("solution") is None else str(r.get("solution")).strip()
        ans = "" if r.get("answer") is None else str(r.get("answer")).strip()
        if not prob or not sol or not ans:
            empty_fields.append({"idx": i, "prob": prob[:80], "ans": ans})
        pk = WS_RE.sub(" ", prob.lower())
        if pk in seen_probs:
            dups.append({"idx": i, "first_idx": seen_probs[pk], "prob": prob[:100]})
        else:
            seen_probs[pk] = i
        if len(CJK_RE.findall(prob + sol)) >= 2:
            cjk_hits.append({"idx": i, "prob": prob[:100]})
        # Check if answer number appears near end of solution
        nums_in_tail = NUMBER_TAIL_RE.findall(sol[-120:])
        try:
            ans_f = float(ans.replace(",", "."))
            tail_floats = []
            for n in nums_in_tail:
                try:
                    tail_floats.append(float(n.replace(",", ".")))
                except ValueError:
                    pass
            if tail_floats and all(abs(tf - ans_f) > 1e-3 for tf in tail_floats):
                ans_mismatch.append({
                    "idx": i,
                    "answer": ans,
                    "sol_tail": sol[-140:],
                    "problem": prob[:140],
                })
        except ValueError:
            ans_mismatch.append({"idx": i, "answer": ans, "non_numeric": True, "sol_tail": sol[-120:]})

    res = {
        "dataset": "BILGEM-AI/Bilge-Tiny-MathQs",
        "num_rows": len(rows),
        "empty_fields": len(empty_fields),
        "duplicate_problems": len(dups),
        "cjk_hits": len(cjk_hits),
        "answer_not_in_solution_tail": len(ans_mismatch),
        "samples_answer_mismatch": ans_mismatch[:15],
        "samples_dups": dups[:10],
    }
    print(f"  rows={len(rows)} | empty={len(empty_fields)} | dups={len(dups)} | cjk={len(cjk_hits)} | tail_mismatch={len(ans_mismatch)}")
    return res


def get_parquet_urls(repo_id: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/default/train"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())


def audit_large_corpus(repo_id: str, bench_items: dict, ngram_index: dict, ngram_n: int):
    t0 = time.time()
    print(f"\n[3/4] Scanning {repo_id} (100% of Parquet shards)...")
    pq_urls = get_parquet_urls(repo_id)
    print(f"  Found {len(pq_urls)} Parquet shards")

    total_rows = 0
    total_chars = 0
    empty_or_short = 0
    cjk_count = 0
    cyrillic_count = 0
    arabic_count = 0
    think_tag_count = 0
    chat_wrapper_count = 0
    rep_loop_count = 0
    exact_dup_count = 0

    seen_hashes = set()
    samples = defaultdict(list)
    contamination_hits = defaultdict(list)  # bench_name -> list of hits
    seen_contam_pairs = set()

    shard_cache = Path("/tmp/pq_scan")
    shard_cache.mkdir(parents=True, exist_ok=True)

    for s_idx, purl in enumerate(pq_urls):
        st = time.time()
        local_pq = shard_cache / f"{repo_id.split('/')[-1]}_{s_idx}.parquet"
        req = urllib.request.Request(purl, headers={"User-Agent": "bilge-corpus-audit/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            with open(local_pq, "wb") as out_f:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)

        pf = pq.ParquetFile(local_pq)
        for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
            col = batch.column("text").to_pylist()
            for text in col:
                row_idx = total_rows
                total_rows += 1
                if not isinstance(text, str):
                    text = "" if text is None else str(text)
                t_strip = text.strip()
                t_len = len(t_strip)
                total_chars += t_len

                if t_len < 30:
                    empty_or_short += 1
                    if len(samples["empty_or_short"]) < 10:
                        samples["empty_or_short"].append({"row": row_idx, "text": t_strip})
                    continue

                # Exact dedup (16-byte blake2b digest saves RAM across 1.3M rows)
                h = hashlib.blake2b(WS_RE.sub(" ", t_strip.lower()).encode("utf-8", errors="ignore"), digest_size=12).digest()
                if h in seen_hashes:
                    exact_dup_count += 1
                    if len(samples["exact_dup"]) < 5:
                        samples["exact_dup"].append({"row": row_idx, "snippet": t_strip[:140]})
                else:
                    seen_hashes.add(h)

                # Script / leakage checks
                if len(CJK_RE.findall(t_strip)) >= 5:
                    cjk_count += 1
                    if len(samples["cjk"]) < 12:
                        samples["cjk"].append({"row": row_idx, "snippet": t_strip[:220]})
                if len(CYRILLIC_RE.findall(t_strip)) >= 10:
                    cyrillic_count += 1
                    if len(samples["cyrillic"]) < 8:
                        samples["cyrillic"].append({"row": row_idx, "snippet": t_strip[:220]})
                if len(ARABIC_RE.findall(t_strip)) >= 15:
                    arabic_count += 1
                    if len(samples["arabic"]) < 8:
                        samples["arabic"].append({"row": row_idx, "snippet": t_strip[:220]})
                if THINK_TAG_RE.search(t_strip):
                    think_tag_count += 1
                    if len(samples["think_tag"]) < 10:
                        samples["think_tag"].append({"row": row_idx, "snippet": t_strip[:220]})
                if CHAT_WRAPPER_RE.search(t_strip[:300]):
                    chat_wrapper_count += 1
                    if len(samples["chat_wrapper"]) < 12:
                        samples["chat_wrapper"].append({"row": row_idx, "snippet": t_strip[:220]})

                is_loop, loop_ex = has_repetition_loop(t_strip)
                if is_loop:
                    rep_loop_count += 1
                    if len(samples["rep_loop"]) < 12:
                        samples["rep_loop"].append({"row": row_idx, "loop": loop_ex, "len": t_len})

                # Contamination check via 10-word sliding window
                words = norm_words(t_strip)
                if len(words) >= ngram_n:
                    cand_uids = set()
                    for i in range(len(words) - ngram_n + 1):
                        ng = " ".join(words[i : i + ngram_n])
                        hit_list = ngram_index.get(ng)
                        if hit_list:
                            cand_uids.update(hit_list)
                    if cand_uids:
                        doc_joined = " " + " ".join(words) + " "
                        doc_word_set = set(words)
                        for uid in cand_uids:
                            bench_name, item_id, b_words, b_raw = bench_items[uid]
                            pair_key = (uid, row_idx)
                            if pair_key in seen_contam_pairs:
                                continue
                            b_joined = " " + " ".join(b_words) + " "
                            exact_sub = b_joined in doc_joined
                            # Also compute 8-gram recall of benchmark item in doc
                            b_8 = {" ".join(b_words[j : j + 8]) for j in range(max(1, len(b_words) - 7))}
                            overlap_w = len(set(b_words) & doc_word_set) / len(set(b_words))
                            if exact_sub or overlap_w >= 0.85:
                                # Find matching context snippet
                                anchor = " ".join(b_words[:6])
                                pos = doc_joined.find(anchor)
                                seen_contam_pairs.add(pair_key)
                                contamination_hits[bench_name].append({
                                    "row": row_idx,
                                    "item_id": item_id,
                                    "exact_substring": exact_sub,
                                    "word_overlap": round(overlap_w, 3),
                                    "bench_preview": b_raw[:180],
                                    "doc_preview": t_strip[:260],
                                })

        # Remove downloaded shard immediately to keep disk usage tiny
        local_pq.unlink(missing_ok=True)
        print(
            f"  shard {s_idx+1}/{len(pq_urls)} done ({time.time()-st:.1f}s) | "
            f"cum_rows={total_rows:,} | dup={exact_dup_count:,} | cjk={cjk_count:,} | "
            f"loop={rep_loop_count:,} | think={think_tag_count:,} | chat={chat_wrapper_count:,} | "
            f"contam={sum(len(v) for v in contamination_hits.values())}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    # Count unique benchmark items contaminated per benchmark
    contam_summary = {}
    contam_samples = {}
    for bname, hits in contamination_hits.items():
        uniq_items = {h["item_id"] for h in hits}
        exact_items = {h["item_id"] for h in hits if h["exact_substring"]}
        contam_summary[bname] = {
            "total_doc_hits": len(hits),
            "unique_bench_items_matched": len(uniq_items),
            "unique_bench_items_exact_substring": len(exact_items),
        }
        # Prioritize exact substring matches in saved samples
        sorted_hits = sorted(hits, key=lambda x: (not x["exact_substring"], -x["word_overlap"]))
        contam_samples[bname] = sorted_hits[:15]

    return {
        "dataset": repo_id,
        "num_rows": total_rows,
        "avg_chars": round(total_chars / max(1, total_rows), 1),
        "elapsed_seconds": elapsed,
        "defects": {
            "empty_or_short_lt30": empty_or_short,
            "exact_duplicate_docs": exact_dup_count,
            "exact_duplicate_pct": round(exact_dup_count / max(1, total_rows) * 100, 3),
            "cjk_leakage_ge5": cjk_count,
            "cjk_pct": round(cjk_count / max(1, total_rows) * 100, 4),
            "cyrillic_ge10": cyrillic_count,
            "arabic_ge15": arabic_count,
            "think_tags": think_tag_count,
            "chat_wrappers": chat_wrapper_count,
            "repetition_loops": rep_loop_count,
            "repetition_loops_pct": round(rep_loop_count / max(1, total_rows) * 100, 4),
        },
        "contamination_summary": contam_summary,
        "contamination_samples": contam_samples,
        "defect_samples": dict(samples),
    }


def main() -> None:
    bench_items, ngram_index, ngram_n = build_benchmark_index(ngram_n=10)
    tiny_res = audit_tiny_mathqs()

    corpora = [
        "BILGEM-AI/BILGE-Wiki-Tr-Plus",
        "BILGEM-AI/BILGE-Synthetic-Math",
        "BILGEM-AI/BILGE-Synthetic-Stories",
        "BILGEM-AI/BILGE-Synthetic-Web",
    ]
    results = {
        "tiny_mathqs": tiny_res,
        "corpora": {},
    }
    for repo_id in corpora:
        res = audit_large_corpus(repo_id, bench_items, ngram_index, ngram_n)
        results["corpora"][repo_id] = res
        # Save incremental checkpoint after each corpus
        (OUT_DIR / "corpus_audit_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n=== FINAL 4.1M CORPUS AUDIT SUMMARY ===")
    for repo_id, res in results["corpora"].items():
        print(f"\n{repo_id} (n={res['num_rows']:,}, avg_chars={res['avg_chars']}):")
        print("  defects:", res["defects"])
        print("  contamination:", res["contamination_summary"])


if __name__ == "__main__":
    main()
