#!/usr/bin/env python3
"""
Official MTEB evaluation of BILGEM-AI/Bilge-embedding-1B on all Turkish tasks in
MTEB(Multilingual, v2.2) (plus any additional Turkish MTEB text tasks), using the exact
ModelMeta registered in the official mteb PR branch (ipekbayrak/mteb@add-bilge-embedding-1b).

Outputs official ResultCache JSON files ready for submission to embeddings-benchmark/results
and uploads a compressed bundle to private HF dataset ipekbayrak/bilge-eval-artifacts.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/out_mteb"))
CACHE_DIR = OUT_DIR / "mteb_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MTEB_GIT_URL = os.environ.get(
    "MTEB_GIT_URL",
    "git+https://github.com/ipekbayrak/mteb.git@add-bilge-embedding-1b",
)
MODEL_ID = "BILGEM-AI/Bilge-embedding-1B"
ARTIFACT_REPO = os.environ.get("ARTIFACT_REPO", "ipekbayrak/bilge-eval-artifacts")
BATCH_SIZE = int(os.environ.get("MTEB_BATCH_SIZE", "64"))


def ensure_packages() -> None:
    pkgs = [
        "transformers>=5.0.0",
        "sentence-transformers>=5.0.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        MTEB_GIT_URL,
    ]
    uv = subprocess.run(["which", "uv"], capture_output=True, text=True)
    cmd = (
        ["uv", "pip", "install", "--system", "-q", "-U", *pkgs]
        if uv.returncode == 0
        else [sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs]
    )
    print("Installing MTEB from PR branch ...", flush=True)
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


def sanity_check_model(model) -> dict:
    """Verify exact parity with BILGEM-AI/Bilge-embedding-1B README similarity numbers."""
    queries = [
        "Grip aşısı ne sıklıkla yaptırılmalı?",
        "Tansiyonu yüksek olan biri günlük hayatında nelere dikkat etmeli?",
    ]
    documents = [
        "Grip virüsü her yıl değiştiği için grip aşısının her sonbahar yeniden yaptırılması önerilir.",
        "Tetanoz aşısı yaklaşık on yıl koruma sağlar; bu süre dolunca hatırlatma dozu yaptırmak gerekir.",
        "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli yürüyüş yapmaları ve kilo vermeleri önerilir.",
        "Kolesterolü düşürmek için hayvansal yağları azaltmak ve sebze, baklagil gibi lifli besinleri daha sık tüketmek gerekir.",
    ]
    st = model.model
    q = st.encode(
        queries,
        prompt="Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: ",
        normalize_embeddings=True,
    )
    d = st.encode(documents, prompt="", normalize_embeddings=True)
    sim = (q @ d.T).tolist()
    argmax = [int(max(range(len(row)), key=lambda j: row[j])) for row in sim]
    res = {
        "shape_q": list(q.shape),
        "shape_d": list(d.shape),
        "sim_matrix": [[round(float(x), 4) for x in row] for row in sim],
        "argmax": argmax,
        "matches_card_argmax_0_2": argmax == [0, 2],
    }
    print("Sanity check vs model card:", json.dumps(res), flush=True)
    assert res["matches_card_argmax_0_2"], f"Sanity check failed: {res}"
    return res


def upload_bundle(tar_path: Path, remote_name: str, tok: str | None) -> str | None:
    if not tok:
        return None
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=ARTIFACT_REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo=remote_name,
            repo_id=ARTIFACT_REPO,
            repo_type="dataset",
        )
        print(f"Uploaded {remote_name} to private HF dataset {ARTIFACT_REPO}", flush=True)
        return f"{ARTIFACT_REPO}/{remote_name}"
    except Exception as e:
        print(f"Artifact upload warning: {e}", flush=True)
        return None


def main() -> None:
    tok = setup_hf_token()
    ensure_packages()

    import mteb
    import torch
    import transformers
    import sentence_transformers

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"GPU: {gpu_name} ({vram_gb} GB) | mteb={mteb.__version__} | st={sentence_transformers.__version__} | tf={transformers.__version__}",
        flush=True,
    )

    model_meta = mteb.get_model_meta(MODEL_ID)
    print("ModelMeta:", model_meta.name, "rev:", model_meta.revision, flush=True)
    model = model_meta.load_model()
    sanity = sanity_check_model(model)

    # 1) All 10 Turkish tasks in MTEB(Multilingual, v2.2), keeping ONLY Turkish & TR<->EN subsets
    bench = mteb.get_benchmark("MTEB(Multilingual, v2.2)")
    mmteb_tur_names = sorted(
        t.metadata.name for t in bench.tasks if "tur" in (t.metadata.languages or [])
    )
    mmteb_tasks = mteb.get_tasks(
        tasks=mmteb_tur_names,
        languages=["tur", "eng"],
        exclusive_language_filter=True,
    )
    # Keep only subsets that involve Turkish (avoid pure eng-Latn subsets like Belebele eng-eng or STS22 en)
    filtered_mmteb = []
    for t in mmteb_tasks:
        tur_subs = [
            s for s in t.hf_subsets
            if any(k in s.lower() for k in ("tur", "tr"))
        ]
        if tur_subs:
            filtered_mmteb.append(mteb.get_task(t.metadata.name, hf_subsets=tur_subs))

    # 2) All 13 additional dedicated Turkish / Turkish-subset MTEB text tasks
    extra_tur_names = [
        "MassiveScenarioClassification",
        "MultilingualSentimentClassification",
        "SIB200Classification.v3",
        "TurkishConstitutionalCourtViolation",
        "TurkishMovieSentimentClassification.v2",
        "TurkishOffensiveLanguageClassification",
        "TurkishProductSentimentClassification.v2",
        "SIB200ClusteringS2S.v2",
        "XNLIV2",
        "MKQARetrieval",
        "TurHistQuadRetrieval",
        "TurkishRAGEvalRetrieval",
        "XQuADRetrieval",
    ]
    extra_tasks = mteb.get_tasks(tasks=extra_tur_names, languages=["tur"])
    tasks = filtered_mmteb + list(extra_tasks)
    print(f"Evaluating {len(tasks)} Turkish MTEB tasks ({len(filtered_mmteb)} MMTEB v2.2 + {len(extra_tasks)} extra):", flush=True)
    for t in tasks:
        print(f"  - [{t.metadata.type:22s}] {t.metadata.name} (subsets={t.hf_subsets})", flush=True)

    cache = mteb.ResultCache(cache_path=CACHE_DIR)
    t0 = time.time()
    summary_rows = []
    failed_tasks = []

    for idx, task in enumerate(tasks, 1):
        t_start = time.time()
        print(f"\n[{idx}/{len(tasks)}] Running {task.metadata.name} ({task.metadata.type}) ...", flush=True)
        try:
            res = mteb.evaluate(
                model,
                task,
                cache=cache,
                encode_kwargs={"batch_size": BATCH_SIZE},
                co2_tracker=False,
            )
            score = res.task_results[0].get_score() if res.task_results else None
            # Extract per-split / per-subset main scores
            sub_scores = {}
            if res.task_results:
                for split_name, entries in res.task_results[0].scores.items():
                    for ent in entries:
                        sub_scores[f"{split_name}:{ent.get('hf_subset', 'default')}"] = round(
                            float(ent.get("main_score", 0.0)) * 100.0, 2
                        )
            el = round(time.time() - t_start, 1)
            row = {
                "task": task.metadata.name,
                "type": task.metadata.type,
                "main_score_pct": round(float(score) * 100.0, 2) if score is not None else None,
                "subset_scores_pct": sub_scores,
                "elapsed_s": el,
            }
            summary_rows.append(row)
            print(f"  -> {task.metadata.name}: {row['main_score_pct']}% ({el}s)", flush=True)
        except Exception as e:
            el = round(time.time() - t_start, 1)
            failed_tasks.append({"task": task.metadata.name, "type": task.metadata.type, "error": str(e), "elapsed_s": el})
            print(f"  !! FAILED {task.metadata.name} ({el}s): {e}", flush=True)

    total_s = round(time.time() - t0, 1)

    # Aggregate by task type
    by_type: dict[str, list[float]] = {}
    for r in summary_rows:
        if r["main_score_pct"] is not None:
            by_type.setdefault(r["type"], []).append(r["main_score_pct"])
    type_means = {k: round(sum(v) / len(v), 2) for k, v in sorted(by_type.items())}
    valid_scores = [r["main_score_pct"] for r in summary_rows if r["main_score_pct"] is not None]
    mean_task = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
    mean_type = round(sum(type_means.values()) / len(type_means), 2) if type_means else None

    summary = {
        "model": MODEL_ID,
        "revision": model_meta.revision,
        "benchmark": "MTEB(Multilingual, v2.2) [languages=tur]",
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "mteb_version": mteb.__version__,
        "sanity_check": sanity,
        "completed_tasks": len(summary_rows),
        "failed_tasks_count": len(failed_tasks),
        "mean_task_pct": mean_task,
        "mean_task_type_pct": mean_type,
        "by_task_type_pct": type_means,
        "total_elapsed_s": total_s,
        "tasks": summary_rows,
        "failed_tasks": failed_tasks,
    }
    summary_path = OUT_DIR / "mteb_bilge_embedding_1b_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Package full official ResultCache + summary
    tar_path = OUT_DIR / "mteb_bilge_embedding_1b_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(summary_path, arcname=summary_path.name)
        results_dir = CACHE_DIR / "results"
        if results_dir.exists():
            tar.add(results_dir, arcname="results")
    upload_bundle(tar_path, "mteb_bilge_embedding_1b_results.tar.gz", tok)

    print("\n=== MTEB BILGE-EMBEDDING-1B TURKISH SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "completed": len(summary_rows),
                "failed": len(failed_tasks),
                "mean_task_pct": mean_task,
                "mean_task_type_pct": mean_type,
                "by_task_type_pct": type_means,
                "total_elapsed_s": total_s,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    for r in summary_rows:
        print(f"  {r['type']:22s} | {r['task']:42s} | {r['main_score_pct']}%", flush=True)


if __name__ == "__main__":
    main()
