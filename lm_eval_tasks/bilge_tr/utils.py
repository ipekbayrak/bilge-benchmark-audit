"""
Shared preprocessing utilities for TÜBİTAK BİLGEM (BILGEM-AI) Turkish benchmarks
in EleutherAI's lm-evaluation-harness.

Datasets supported:
  - BILGEM-AI/ARC-Challenge-TR (test, 1,172 rows)
  - BILGEM-AI/Hellaswag-TR     (validation, 1,554 rows)
  - BILGEM-AI/PIQA-TR          (train 150 / validation 1,838 rows)
  - BILGEM-AI/GSM8K-TR         (train 7,473 / test 1,319 rows)
"""

from __future__ import annotations

import ast
import json
from typing import Any

import datasets


def _parse_structured(val: Any) -> Any:
    """Safely parse dict/list fields even if serialized as Python/JSON strings."""
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return ast.literal_eval(s)
            except Exception:
                return json.loads(s)
    return val


def process_arc_challenge_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalize BILGEM-AI/ARC-Challenge-TR for multiple-choice evaluation.

    Handles both A/B/C/D(/E) and 1/2/3/4 answerKey formats dynamically, and
    strips internal __translation_* metadata columns.
    """
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        choices_obj = _parse_structured(doc["choices translated"])
        texts = [str(t).strip() for t in choices_obj["text"]]
        labels = [str(l).strip() for l in choices_obj["label"]]
        answer_key = str(doc["answerKey"]).strip()
        if answer_key not in labels:
            raise ValueError(
                f"ARC-Challenge-TR id={doc.get('id')}: answerKey={answer_key!r} not in labels={labels!r}"
            )
        gold_idx = labels.index(answer_key)
        return {
            "id": str(doc.get("id", "")),
            "question_tr": str(doc["question translated"]).strip(),
            "choices": texts,
            "labels": labels,
            "gold": gold_idx,
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_arc_challenge_tr_mc(dataset: datasets.Dataset) -> datasets.Dataset:
    """Multiple-choice label-scoring formulation for BILGEM-AI/ARC-Challenge-TR.

    Presents the Turkish question together with all labeled Turkish options
    (A/B/C/D or 1/2/3/4) and scores the option labels directly.
    """
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        choices_obj = _parse_structured(doc["choices translated"])
        texts = [str(t).strip() for t in choices_obj["text"]]
        labels = [str(l).strip() for l in choices_obj["label"]]
        answer_key = str(doc["answerKey"]).strip()
        if answer_key not in labels:
            raise ValueError(
                f"ARC-Challenge-TR id={doc.get('id')}: answerKey={answer_key!r} not in labels={labels!r}"
            )
        gold_idx = labels.index(answer_key)
        opts_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
        prompt = f"Soru: {str(doc['question translated']).strip()}\n{opts_block}\nCevap:"
        return {
            "id": str(doc.get("id", "")),
            "prompt": prompt,
            "choices": labels,
            "gold": gold_idx,
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_hellaswag_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalize BILGEM-AI/Hellaswag-TR for multiple-choice continuation evaluation.

    Preserves the full `question` string (including `[başlık]`, `[bölüm]`, `[adım]`
    markers) per the official BILGEM-AI dataset card recommendation.
    """
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        raw_choices = _parse_structured(doc["choices"])
        labels = [str(c["label"]).strip() for c in raw_choices]
        texts = [str(c["text"]).strip() for c in raw_choices]
        answer = str(doc["answer"]).strip()
        if answer not in labels:
            raise ValueError(
                f"Hellaswag-TR id={doc.get('id')}: answer={answer!r} not in labels={labels!r}"
            )
        gold_idx = labels.index(answer)
        return {
            "id": str(doc.get("id", "")),
            "query": str(doc["question"]).strip(),
            "choices": texts,
            "gold": gold_idx,
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_piqa_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalize BILGEM-AI/PIQA-TR for 2-way physical commonsense evaluation."""
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "goal_tr": str(doc["goal_tr"]).strip(),
            "choices": [str(doc["sol1_tr"]).strip(), str(doc["sol2_tr"]).strip()],
            "gold": int(str(doc["label"]).strip()),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)


def process_gsm8k_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalize BILGEM-AI/GSM8K-TR for generative math word problem evaluation."""
    def _process_doc(doc: dict[str, Any]) -> dict[str, Any]:
        return {
            "question_tr": str(doc["question translated"]).strip(),
            "answer_tr": str(doc["answer translated"]).strip(),
            "gold_answer": str(doc["gold_answer"]).strip(),
        }

    return dataset.map(_process_doc, remove_columns=dataset.column_names)
