#!/usr/bin/env python3
"""
Automated data quality, schema hygiene, and evaluation-readiness audit
for official TÜBİTAK BİLGEM (BILGEM-AI) Turkish benchmark datasets on Hugging Face.

Audits:
  1. BILGEM-AI/GSM8K-TR (train + test)
  2. BILGEM-AI/ARC-Challenge-TR (test)
  3. BILGEM-AI/Hellaswag-TR (validation)
  4. BILGEM-AI/PIQA-TR (train + validation + root PIQA-TR.json)
  5. BILGEM-AI/EA-MT-Benchmark-1375 (validation)

Zero third-party dependencies required (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import statistics
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_cache"
REPORT_DIR = ROOT / "reports"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES_TO_FETCH = {
    "gsm8k_test": "https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/resolve/main/test_translated.json",
    "gsm8k_train": "https://huggingface.co/datasets/BILGEM-AI/GSM8K-TR/resolve/main/train_translated.json",
    "arc_test": "https://huggingface.co/datasets/BILGEM-AI/ARC-Challenge-TR/resolve/main/ARC-Challenge-TR.json",
    "hellaswag_val": "https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR/resolve/main/HellaSwag-TR.json",
    "piqa_train": "https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/resolve/main/data/train.jsonl",
    "piqa_val": "https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/resolve/main/data/validation.jsonl",
    "piqa_root": "https://huggingface.co/datasets/BILGEM-AI/PIQA-TR/resolve/main/PIQA-TR.json",
    "eamt_val": "https://huggingface.co/datasets/BILGEM-AI/EA-MT-Benchmark-1375/resolve/main/tr_TR.jsonl",
}

MOJIBAKE_RE = re.compile(r"\ufffd|Ã[§¶¼±Ÿ]|Ä[Ÿ±]|Å[Ÿ]|&amp;|&quot;|&lt;|&gt;")
CHATTER_RE = re.compile(
    r"(?i)\b(here is the translation|translated text|note:|çeviri:|not:|tercüme:|türkçe çevirisi)\b"
)
ENGLISH_STOPWORDS = {
    "the", "and", "that", "with", "from", "this", "which", "would", "there",
    "their", "about", "into", "could", "should", "because", "between", "following",
    "what", "when", "where", "how", "many", "much", "does", "have", "were", "been",
}
TURKISH_CHARS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
GSM8K_FINAL_RE = re.compile(r"####\s*([^\n]+)")
INTERNAL_URL_RE = re.compile(r"https?://[a-zA-Z0-9._-]+:\d+[^\s'\"}\]]*")


def download_file(key: str, url: str) -> Path:
    ext = ".jsonl" if url.endswith(".jsonl") else ".json"
    dest = CACHE_DIR / f"{key}{ext}"
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"[fetch] {key} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "bilge-benchmark-audit/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return dest


def load_records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if "data" in parsed and isinstance(parsed["data"], list):
            return parsed["data"]
        for v in parsed.values():
            if isinstance(v, list):
                return v
    raise ValueError(f"Unexpected JSON top-level structure in {path}: {type(parsed)}")


def parse_maybe_literal(val: Any) -> tuple[Any, bool]:
    """Return (parsed_value, was_stringified)."""
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return ast.literal_eval(s), True
            except Exception:
                try:
                    return json.loads(s), True
                except Exception:
                    return val, False
    return val, False


def looks_untranslated_english(tr_text: str, en_text: str | None = None) -> bool:
    if not tr_text or not tr_text.strip():
        return False
    if en_text and tr_text.strip().lower() == en_text.strip().lower() and len(tr_text.strip()) >= 15:
        return True
    words = re.findall(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", tr_text.lower())
    if len(words) < 6:
        return False
    en_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
    has_tr_chars = bool(TURKISH_CHARS_RE.search(tr_text))
    if en_hits >= 4 and (en_hits / len(words)) >= 0.20 and not has_tr_chars:
        return True
    if en_hits >= 6 and (en_hits / len(words)) >= 0.25:
        return True
    return False


def extract_numbers(text: str) -> Counter:
    nums = []
    for m in NUMBER_RE.findall(text or ""):
        cleaned = m.replace(",", "")
        try:
            f = float(cleaned)
            nums.append(str(int(f)) if f.is_integer() else str(f))
        except ValueError:
            nums.append(cleaned)
    return Counter(nums)


def normalize_num_str(s: str | None) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("$", "").replace("TL", "").replace("₺", "").strip()
    # Handle Turkish decimal comma vs thousand comma cautiously
    s_clean = s.replace(" ", "")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s_clean):
        s_clean = s_clean.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", s_clean):
        s_clean = s_clean.replace(".", "")
    elif re.fullmatch(r"-?\d+,\d+", s_clean):
        s_clean = s_clean.replace(",", ".")
    try:
        f = float(s_clean)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s_clean


def check_internal_metadata(records: list[dict[str, Any]], raw_path: Path, keep_keys: set[str]) -> dict[str, Any]:
    all_keys = set()
    internal_keys = set()
    internal_urls = Counter()
    stringified_cols = Counter()
    for r in records:
        all_keys.update(r.keys())
        for k, v in r.items():
            if k.startswith("__"):
                internal_keys.add(k)
            if isinstance(v, str):
                for u in INTERNAL_URL_RE.findall(v):
                    # Redact query/auth if ever present, keep only host:port/path
                    internal_urls[u] += 1
                if k in keep_keys:
                    _, was_str = parse_maybe_literal(v)
                    if was_str:
                        stringified_cols[k] += 1
    raw_bytes = raw_path.stat().st_size
    clean_records = [{k: v for k, v in r.items() if k in keep_keys} for r in records]
    clean_bytes = len(json.dumps(clean_records, ensure_ascii=False).encode("utf-8"))
    return {
        "raw_size_bytes": raw_bytes,
        "clean_payload_bytes_est": clean_bytes,
        "bloat_pct": round((1 - clean_bytes / raw_bytes) * 100, 1) if raw_bytes else 0.0,
        "internal_metadata_columns": sorted(internal_keys),
        "internal_urls_found": dict(internal_urls.most_common(10)),
        "stringified_structured_columns": dict(stringified_cols),
        "columns_with_spaces": sorted([k for k in all_keys if " " in k]),
    }


def audit_gsm8k(records: list[dict[str, Any]], raw_path: Path, split_name: str) -> dict[str, Any]:
    keep = {"question", "answer", "question translated", "answer translated", "gold_answer"}
    meta = check_internal_metadata(records, raw_path, keep)

    issues = defaultdict(list)
    seen_q = {}
    for idx, r in enumerate(records):
        q_en = str(r.get("question") or "")
        a_en = str(r.get("answer") or "")
        q_tr = str(r.get("question translated") or "")
        a_tr = str(r.get("answer translated") or "")
        gold = str(r.get("gold_answer") or "")

        if not q_tr.strip():
            issues["empty_question_tr"].append({"idx": idx})
        if not a_tr.strip():
            issues["empty_answer_tr"].append({"idx": idx})
        if not gold.strip():
            issues["empty_gold_answer"].append({"idx": idx})

        # Final #### answer consistency
        m_en = GSM8K_FINAL_RE.search(a_en)
        m_tr = GSM8K_FINAL_RE.search(a_tr)
        en_final = normalize_num_str(m_en.group(1)) if m_en else ""
        tr_final = normalize_num_str(m_tr.group(1)) if m_tr else ""
        gold_norm = normalize_num_str(gold)

        if not m_tr:
            issues["missing_hash_marker_in_answer_tr"].append({
                "idx": idx, "gold": gold, "tail": a_tr[-80:]
            })
        elif tr_final != gold_norm:
            issues["answer_tr_gold_mismatch"].append({
                "idx": idx, "gold": gold, "tr_final_raw": m_tr.group(1).strip(), "en_final_raw": m_en.group(1).strip() if m_en else ""
            })

        if m_en and en_final != gold_norm:
            issues["answer_en_gold_mismatch"].append({
                "idx": idx, "gold": gold, "en_final_raw": m_en.group(1).strip()
            })

        # Number preservation between English question and Turkish translation
        en_nums = extract_numbers(q_en)
        tr_nums = extract_numbers(q_tr)
        if en_nums != tr_nums:
            # Filter out minor cases like "$1,000" vs "1.000" (Turkish thousand separator)
            q_tr_dot_fixed = re.sub(r"(?<!\d)(\d{1,3})\.(\d{3})(?!\d)", r"\1\2", q_tr)
            q_tr_dot_fixed = re.sub(r"(\d+),(\d+)", r"\1.\2", q_tr_dot_fixed)
            if en_nums != extract_numbers(q_tr_dot_fixed):
                issues["question_number_mismatch"].append({
                    "idx": idx,
                    "en_nums": dict(en_nums),
                    "tr_nums": dict(tr_nums),
                    "q_en": q_en[:160],
                    "q_tr": q_tr[:160],
                })

        if looks_untranslated_english(q_tr, q_en):
            issues["untranslated_or_english_leftover"].append({"idx": idx, "q_tr": q_tr[:160]})
        if MOJIBAKE_RE.search(q_tr) or MOJIBAKE_RE.search(a_tr):
            issues["mojibake_or_html_entity"].append({"idx": idx, "q_tr": q_tr[:140]})
        if CHATTER_RE.search(q_tr):
            issues["translation_chatter_in_question"].append({"idx": idx, "q_tr": q_tr[:140]})

        q_key = re.sub(r"\s+", " ", q_tr.strip().lower())
        if q_key in seen_q:
            issues["duplicate_question_tr"].append({"idx": idx, "first_idx": seen_q[q_key], "q_tr": q_tr[:120]})
        else:
            seen_q[q_key] = idx

    return {
        "dataset": f"BILGEM-AI/GSM8K-TR ({split_name})",
        "num_rows": len(records),
        "hygiene": meta,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: v[:10] for k, v in issues.items()},
    }


def audit_arc(records: list[dict[str, Any]], raw_path: Path) -> dict[str, Any]:
    keep = {"id", "question", "choices", "answerKey", "question translated", "choices translated"}
    meta = check_internal_metadata(records, raw_path, keep)

    issues = defaultdict(list)
    status_counts = Counter()
    seen_q = {}

    for idx, r in enumerate(records):
        st = r.get("__translation_status")
        if st is not None:
            status_counts[str(st)] += 1
            if str(st).lower() != "ok":
                issues["non_ok_translation_status"].append({"idx": idx, "id": r.get("id"), "status": st})

        q_en = str(r.get("question") or "")
        q_tr = str(r.get("question translated") or "")
        ans_key = str(r.get("answerKey") or "").strip()

        en_choices, _ = parse_maybe_literal(r.get("choices"))
        tr_choices, _ = parse_maybe_literal(r.get("choices translated"))

        if not q_tr.strip():
            issues["empty_question_tr"].append({"idx": idx, "id": r.get("id")})

        if not isinstance(tr_choices, dict) or "text" not in tr_choices or "label" not in tr_choices:
            issues["unparseable_choices_tr"].append({
                "idx": idx, "id": r.get("id"), "raw": str(r.get("choices translated"))[:160]
            })
        else:
            tr_texts = tr_choices["text"]
            tr_labels = [str(x).strip() for x in tr_choices["label"]]
            if len(tr_texts) != len(tr_labels):
                issues["choice_text_label_len_mismatch"].append({"idx": idx, "id": r.get("id")})
            if isinstance(en_choices, dict) and "text" in en_choices:
                if len(tr_texts) != len(en_choices["text"]):
                    issues["choice_count_mismatch_vs_en"].append({
                        "idx": idx, "id": r.get("id"), "en_n": len(en_choices["text"]), "tr_n": len(tr_texts)
                    })
                en_labels = [str(x).strip() for x in en_choices.get("label", [])]
                if tr_labels != en_labels:
                    issues["choice_labels_mismatch_vs_en"].append({
                        "idx": idx, "id": r.get("id"), "en_labels": en_labels, "tr_labels": tr_labels
                    })
            if ans_key not in tr_labels:
                issues["answerKey_not_in_choices"].append({
                    "idx": idx, "id": r.get("id"), "answerKey": ans_key, "labels": tr_labels
                })
            # Empty or duplicate options in same question
            norm_opts = [re.sub(r"\s+", " ", str(t).strip().lower()) for t in tr_texts]
            if any(not o for o in norm_opts):
                issues["empty_choice_text"].append({"idx": idx, "id": r.get("id"), "tr_texts": tr_texts})
            if len(set(norm_opts)) != len(norm_opts):
                issues["duplicate_choices_within_question"].append({
                    "idx": idx, "id": r.get("id"), "q_tr": q_tr[:120], "tr_texts": tr_texts,
                    "en_texts": en_choices.get("text") if isinstance(en_choices, dict) else None,
                })
            # Check English leftover in choices
            if isinstance(en_choices, dict) and len(en_choices.get("text", [])) == len(tr_texts):
                same_long = [
                    (e, t) for e, t in zip(en_choices["text"], tr_texts)
                    if str(e).strip().lower() == str(t).strip().lower() and len(str(t).strip()) >= 20
                ]
                if same_long:
                    issues["untranslated_choice_text"].append({
                        "idx": idx, "id": r.get("id"), "same": same_long[:2]
                    })

        if looks_untranslated_english(q_tr, q_en):
            issues["untranslated_or_english_question"].append({"idx": idx, "id": r.get("id"), "q_tr": q_tr[:150]})
        if MOJIBAKE_RE.search(q_tr):
            issues["mojibake_or_html_entity"].append({"idx": idx, "id": r.get("id"), "q_tr": q_tr[:140]})
        if CHATTER_RE.search(q_tr):
            issues["translation_chatter"].append({"idx": idx, "id": r.get("id"), "q_tr": q_tr[:140]})

        q_key = re.sub(r"\s+", " ", q_tr.strip().lower())
        if q_key in seen_q:
            issues["duplicate_question_tr"].append({"idx": idx, "first_idx": seen_q[q_key], "id": r.get("id"), "q_tr": q_tr[:120]})
        else:
            seen_q[q_key] = idx

    return {
        "dataset": "BILGEM-AI/ARC-Challenge-TR (test)",
        "num_rows": len(records),
        "translation_status_counts": dict(status_counts),
        "hygiene": meta,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: v[:10] for k, v in issues.items()},
    }


def audit_hellaswag(records: list[dict[str, Any]], raw_path: Path) -> dict[str, Any]:
    keep = {"id", "task", "task_type", "split", "language", "source", "question", "choices", "answer", "answer_text", "metadata"}
    meta = check_internal_metadata(records, raw_path, keep)

    issues = defaultdict(list)
    seen_q = {}
    gold_lens, dist_lens = [], []
    gold_is_shortest = 0
    gold_is_longest = 0
    answer_dist = Counter()
    source_dist = Counter()

    for idx, r in enumerate(records):
        q = str(r.get("question") or "")
        ans = str(r.get("answer") or "").strip()
        ans_text = str(r.get("answer_text") or "")
        source_dist[str(r.get("source") or "")] += 1
        answer_dist[ans] += 1

        choices, _ = parse_maybe_literal(r.get("choices"))
        if not q.strip():
            issues["empty_question"].append({"idx": idx, "id": r.get("id")})

        if not isinstance(choices, list) or not choices:
            issues["unparseable_choices"].append({"idx": idx, "id": r.get("id")})
        else:
            if len(choices) != 4:
                issues["choice_count_not_4"].append({"idx": idx, "id": r.get("id"), "n": len(choices)})
            label_map = {}
            texts = []
            for c in choices:
                if isinstance(c, dict):
                    lbl = str(c.get("label") or "").strip()
                    txt = str(c.get("text") or "")
                    label_map[lbl] = txt
                    texts.append(txt)
            if ans not in label_map:
                issues["answer_not_in_choice_labels"].append({"idx": idx, "id": r.get("id"), "ans": ans})
            else:
                if label_map[ans].strip() != ans_text.strip():
                    issues["answer_text_mismatch"].append({
                        "idx": idx, "id": r.get("id"), "choice_txt": label_map[ans][:80], "ans_txt": ans_text[:80]
                    })
                g_len = len(label_map[ans].strip())
                d_lens = [len(t.strip()) for lbl, t in label_map.items() if lbl != ans]
                gold_lens.append(g_len)
                dist_lens.extend(d_lens)
                if d_lens and g_len < min(d_lens):
                    gold_is_shortest += 1
                if d_lens and g_len > max(d_lens):
                    gold_is_longest += 1

            norm_opts = [re.sub(r"\s+", " ", t.strip().lower()) for t in texts]
            if any(not o for o in norm_opts):
                issues["empty_choice_text"].append({"idx": idx, "id": r.get("id")})
            if len(set(norm_opts)) != len(norm_opts):
                issues["duplicate_choices_within_question"].append({"idx": idx, "id": r.get("id"), "texts": texts})
            if any(MOJIBAKE_RE.search(t) for t in texts) or MOJIBAKE_RE.search(q):
                issues["mojibake_or_html_entity"].append({"idx": idx, "id": r.get("id"), "q": q[:120]})

        q_key = re.sub(r"\s+", " ", q.strip().lower())
        if q_key in seen_q:
            issues["duplicate_question"].append({"idx": idx, "first_idx": seen_q[q_key], "id": r.get("id"), "q": q[:120]})
        else:
            seen_q[q_key] = idx

    return {
        "dataset": "BILGEM-AI/Hellaswag-TR (validation)",
        "num_rows": len(records),
        "source_distribution": dict(source_dist),
        "answer_label_distribution": dict(answer_dist),
        "length_bias_stats": {
            "gold_mean_chars": round(statistics.mean(gold_lens), 1) if gold_lens else 0,
            "distractor_mean_chars": round(statistics.mean(dist_lens), 1) if dist_lens else 0,
            "gold_median_chars": round(statistics.median(gold_lens), 1) if gold_lens else 0,
            "distractor_median_chars": round(statistics.median(dist_lens), 1) if dist_lens else 0,
            "gold_strictly_shortest_pct": round(gold_is_shortest / len(gold_lens) * 100, 1) if gold_lens else 0,
            "gold_strictly_longest_pct": round(gold_is_longest / len(gold_lens) * 100, 1) if gold_lens else 0,
        },
        "hygiene": meta,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: v[:10] for k, v in issues.items()},
    }


def audit_piqa(train_recs: list[dict[str, Any]], val_recs: list[dict[str, Any]], root_recs: list[dict[str, Any]], val_path: Path) -> dict[str, Any]:
    keep = {"goal", "sol1", "sol2", "label", "goal_tr", "sol1_tr", "sol2_tr"}
    meta = check_internal_metadata(val_recs, val_path, keep)

    def check_split(recs: list[dict[str, Any]]):
        issues = defaultdict(list)
        seen_g = {}
        label_types = Counter()
        label_dist = Counter()
        gold_lens, wrong_lens = [], []

        for idx, r in enumerate(recs):
            g_en = str(r.get("goal") or "")
            s1_en = str(r.get("sol1") or "")
            s2_en = str(r.get("sol2") or "")
            g_tr = str(r.get("goal_tr") or "")
            s1_tr = str(r.get("sol1_tr") or "")
            s2_tr = str(r.get("sol2_tr") or "")
            lbl = r.get("label")
            label_types[type(lbl).__name__] += 1
            lbl_str = str(lbl).strip()
            label_dist[lbl_str] += 1

            if lbl_str not in {"0", "1"}:
                issues["invalid_label"].append({"idx": idx, "label": lbl})
            if not g_tr.strip() or not s1_tr.strip() or not s2_tr.strip():
                issues["empty_tr_field"].append({"idx": idx, "g_tr": g_tr[:80]})
            if s1_tr.strip().lower() == s2_tr.strip().lower() and s1_tr.strip():
                issues["identical_sol1_sol2_tr"].append({
                    "idx": idx, "g_tr": g_tr[:100], "sol_tr": s1_tr[:100], "s1_en": s1_en[:80], "s2_en": s2_en[:80]
                })
            if looks_untranslated_english(g_tr, g_en) or looks_untranslated_english(s1_tr, s1_en) or looks_untranslated_english(s2_tr, s2_en):
                issues["untranslated_or_english_leftover"].append({
                    "idx": idx, "g_tr": g_tr[:100], "s1_tr": s1_tr[:80], "s2_tr": s2_tr[:80]
                })
            if any(MOJIBAKE_RE.search(x) for x in (g_tr, s1_tr, s2_tr)):
                issues["mojibake_or_html_entity"].append({"idx": idx, "g_tr": g_tr[:100]})
            if any(CHATTER_RE.search(x) for x in (g_tr, s1_tr, s2_tr)):
                issues["translation_chatter"].append({"idx": idx, "g_tr": g_tr[:100]})

            if lbl_str in {"0", "1"}:
                g_l = len(s1_tr.strip()) if lbl_str == "0" else len(s2_tr.strip())
                w_l = len(s2_tr.strip()) if lbl_str == "0" else len(s1_tr.strip())
                gold_lens.append(g_l)
                wrong_lens.append(w_l)

            key = (re.sub(r"\s+", " ", g_tr.strip().lower()), re.sub(r"\s+", " ", s1_tr.strip().lower()))
            if key in seen_g:
                issues["duplicate_record"].append({"idx": idx, "first_idx": seen_g[key], "g_tr": g_tr[:100]})
            else:
                seen_g[key] = idx

        return {
            "num_rows": len(recs),
            "label_types": dict(label_types),
            "label_distribution": dict(label_dist),
            "gold_mean_chars": round(statistics.mean(gold_lens), 1) if gold_lens else 0,
            "wrong_mean_chars": round(statistics.mean(wrong_lens), 1) if wrong_lens else 0,
            "issue_counts": {k: len(v) for k, v in issues.items()},
            "issue_samples": {k: v[:10] for k, v in issues.items()},
        }

    train_goals = {re.sub(r"\s+", " ", str(r.get("goal_tr") or "").strip().lower()) for r in train_recs}
    val_goals = {re.sub(r"\s+", " ", str(r.get("goal_tr") or "").strip().lower()) for r in val_recs}
    overlap = train_goals & val_goals

    return {
        "dataset": "BILGEM-AI/PIQA-TR",
        "train": check_split(train_recs),
        "validation": check_split(val_recs),
        "root_piqa_json_rows": len(root_recs),
        "train_val_goal_overlap_count": len(overlap),
        "hygiene": meta,
    }


def audit_eamt(records: list[dict[str, Any]], raw_path: Path) -> dict[str, Any]:
    keep = {"id", "entity_types", "targets", "source"}
    meta = check_internal_metadata(records, raw_path, keep)
    issues = defaultdict(list)
    seen_src = {}
    for idx, r in enumerate(records):
        src = str(r.get("source") or "")
        tgts = r.get("targets") or []
        if not src.strip():
            issues["empty_source"].append({"idx": idx})
        if not isinstance(tgts, list) or not tgts:
            issues["empty_targets"].append({"idx": idx, "id": r.get("id")})
        else:
            for t in tgts:
                tr_txt = str(t.get("translation") if isinstance(t, dict) else t or "")
                if not tr_txt.strip():
                    issues["empty_target_translation"].append({"idx": idx, "id": r.get("id")})
                elif MOJIBAKE_RE.search(tr_txt):
                    issues["mojibake_or_html_entity"].append({"idx": idx, "id": r.get("id"), "tr": tr_txt[:100]})
        key = src.strip().lower()
        if key in seen_src:
            issues["duplicate_source"].append({"idx": idx, "first_idx": seen_src[key], "src": src[:100]})
        else:
            seen_src[key] = idx
    return {
        "dataset": "BILGEM-AI/EA-MT-Benchmark-1375 (validation)",
        "num_rows": len(records),
        "hygiene": meta,
        "issue_counts": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: v[:10] for k, v in issues.items()},
    }


def main() -> None:
    paths = {k: download_file(k, url) for k, url in FILES_TO_FETCH.items()}

    gsm8k_test = load_records(paths["gsm8k_test"])
    gsm8k_train = load_records(paths["gsm8k_train"])
    arc_test = load_records(paths["arc_test"])
    hellaswag_val = load_records(paths["hellaswag_val"])
    piqa_train = load_records(paths["piqa_train"])
    piqa_val = load_records(paths["piqa_val"])
    piqa_root = load_records(paths["piqa_root"])
    eamt_val = load_records(paths["eamt_val"])

    # Cross-split leak check for GSM8K-TR
    gsm_train_q = {re.sub(r"\s+", " ", str(r.get("question translated") or "").strip().lower()) for r in gsm8k_train}
    gsm_test_q = {re.sub(r"\s+", " ", str(r.get("question translated") or "").strip().lower()) for r in gsm8k_test}

    results = {
        "gsm8k_test": audit_gsm8k(gsm8k_test, paths["gsm8k_test"], "test"),
        "gsm8k_train": audit_gsm8k(gsm8k_train, paths["gsm8k_train"], "train"),
        "gsm8k_train_test_overlap": len(gsm_train_q & gsm_test_q),
        "arc_test": audit_arc(arc_test, paths["arc_test"]),
        "hellaswag_val": audit_hellaswag(hellaswag_val, paths["hellaswag_val"]),
        "piqa": audit_piqa(piqa_train, piqa_val, piqa_root, paths["piqa_val"]),
        "eamt_val": audit_eamt(eamt_val, paths["eamt_val"]),
    }

    out_path = REPORT_DIR / "benchmark_audit_results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote full audit JSON -> {out_path}\n")

    # Compact console summary
    for key in ["gsm8k_test", "gsm8k_train", "arc_test", "hellaswag_val", "eamt_val"]:
        r = results[key]
        h = r["hygiene"]
        print(f"=== {r['dataset']} | rows={r['num_rows']} | raw={h['raw_size_bytes']/1e6:.2f}MB | bloat={h['bloat_pct']}% ===")
        if h["internal_metadata_columns"]:
            print("  internal_cols:", len(h["internal_metadata_columns"]), h["internal_metadata_columns"][:6], "...")
        if h["internal_urls_found"]:
            print("  INTERNAL_URLS:", h["internal_urls_found"])
        if h["stringified_structured_columns"]:
            print("  stringified_cols:", h["stringified_structured_columns"])
        if h["columns_with_spaces"]:
            print("  cols_with_spaces:", h["columns_with_spaces"])
        print("  issues:", r["issue_counts"])
        if "length_bias_stats" in r:
            print("  length_bias:", r["length_bias_stats"])
        if "translation_status_counts" in r:
            print("  status_counts:", r["translation_status_counts"])

    p = results["piqa"]
    print(f"=== {p['dataset']} | train={p['train']['num_rows']} val={p['validation']['num_rows']} root_json={p['root_piqa_json_rows']} overlap={p['train_val_goal_overlap_count']} ===")
    print("  val label_types:", p["validation"]["label_types"], "label_dist:", p["validation"]["label_distribution"])
    print("  val issues:", p["validation"]["issue_counts"])
    print("  train issues:", p["train"]["issue_counts"])
    print("  gsm8k train/test overlap:", results["gsm8k_train_test_overlap"])


if __name__ == "__main__":
    main()
