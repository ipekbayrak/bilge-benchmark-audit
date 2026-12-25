#!/usr/bin/env python3
"""Generate publication-grade executive PNG charts from verified BİLGE experiment JSON reports."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
    }
)


def build_chart1_embed_compression() -> Path | None:
    p = REPORTS / "bilge_embed_enterprise_rag.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    p1 = d.get("part1_compression", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = {
        "BILGEM-AI/Bilge-embedding-1B": "#0B6E4F",
        "Qwen/Qwen3-Embedding-4B": "#2B59C3",
        "intfloat/multilingual-e5-large-instruct": "#D95F02",
        "BAAI/bge-m3": "#7570B3",
        "Qwen/Qwen3-Embedding-0.6B": "#888888",
    }
    labels = {
        "BILGEM-AI/Bilge-embedding-1B": "Bilge-embedding-1B (1.27B)",
        "Qwen/Qwen3-Embedding-4B": "Qwen3-Embedding-4B (4.0B)",
        "intfloat/multilingual-e5-large-instruct": "multilingual-e5-large-inst (0.56B)",
        "BAAI/bge-m3": "bge-m3 (0.57B)",
        "Qwen/Qwen3-Embedding-0.6B": "Qwen3-Embedding-0.6B (0.6B)",
    }

    # Left panel: RAM per 1M vectors (GB, log scale) vs Macro nDCG@10 across 4 Turkish MTEB Retrieval tasks
    for mid, v in p1.items():
        if v.get("status") != "ok":
            continue
        dim = v["dim"]
        m = v["macro_mean_4datasets"]
        # Strictly monotone storage points: 1-bit Binary -> Int8 512d -> Full Int8 -> Full FP32
        pts = [
            (dim / 8.0 / 1000.0, m[f"binary_{dim}d"]["ndcg_at_10"], "^"),
            (512 * 1 / 1000.0, m["int8_512d"]["ndcg_at_10"], "D"),
            (dim * 1 / 1000.0, m[f"int8_{dim}d"]["ndcg_at_10"], "s"),
            (dim * 4 / 1000.0, m[f"fp32_{dim}d"]["ndcg_at_10"], "o"),
        ]
        pts_sorted = sorted(pts, key=lambda x: x[0])
        xs = [x[0] for x in pts_sorted]
        ys = [x[1] for x in pts_sorted]
        lw = 2.6 if "Bilge" in mid else 1.7
        ax1.plot(xs, ys, color=colors[mid], linewidth=lw, alpha=0.88, label=labels[mid])
        for x, y, mk in pts_sorted:
            ms = 85 if "Bilge" in mid else 48
            ax1.scatter([x], [y], color=colors[mid], marker=mk, s=ms, zorder=5, edgecolors="white", linewidth=0.8)

    # Annotate Bilge hero points cleanly in whitespace
    b = p1["BILGEM-AI/Bilge-embedding-1B"]["macro_mean_4datasets"]
    ax1.annotate(
        f"Bilge 1-bit Binary: 0.256 GB/1M · {b['binary_2048d']['ndcg_at_10']:.2f}% (32× küçük)",
        xy=(0.256, b["binary_2048d"]["ndcg_at_10"]),
        xytext=(0.14, 83.0),
        fontsize=8.3,
        fontweight="bold",
        color="#0B6E4F",
        arrowprops={"arrowstyle": "->", "color": "#0B6E4F", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EBF7F2", "ec": "#0B6E4F", "lw": 0.9},
    )
    ax1.annotate(
        f"e5-large Binary\n{p1['intfloat/multilingual-e5-large-instruct']['macro_mean_4datasets']['binary_1024d']['ndcg_at_10']:.1f}% (-20.2 pt)",
        xy=(0.128, p1["intfloat/multilingual-e5-large-instruct"]["macro_mean_4datasets"]["binary_1024d"]["ndcg_at_10"]),
        xytext=(0.24, 59.5),
        fontsize=8,
        color="#D95F02",
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 1.1},
    )

    ax1.set_xscale("log")
    ax1.set_xticks([0.128, 0.256, 0.512, 1.024, 2.048, 4.096, 8.192, 10.24])
    ax1.set_xticklabels(["0.13", "0.26", "0.51", "1.0", "2.0", "4.1", "8.2", "10.2"])
    ax1.set_xlabel("1 Milyon Vektör Bellek Maliyeti (GB, log ölçek) — ▲ 1-bit · ◆ 512d Int8 · ■ Int8 · ● FP32")
    ax1.set_ylabel("4 Türkçe MTEB Retrieval Ort. nDCG@10 (%)")
    ax1.set_title("A. Bellek Sıkıştırma vs. Arama Kalitesi (Soldaki 32× Daha Ucuz)")
    ax1.set_ylim(55, 86.2)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Right panel: Encoding Throughput (docs/sec) vs Binary/FP32 Quality
    mids = [m for m in colors if m in p1 and p1[m].get("status") == "ok"]
    short_names = ["Bilge-1B", "Qwen3-4B", "e5-large", "bge-m3", "Qwen3-0.6B"]
    fp32_vals = [p1[m]["macro_mean_4datasets"][f"fp32_{p1[m]['dim']}d"]["ndcg_at_10"] for m in mids]
    bin_vals = [p1[m]["macro_mean_4datasets"][f"binary_{p1[m]['dim']}d"]["ndcg_at_10"] for m in mids]
    speeds = [np.mean([ds["docs_per_sec"] for ds in p1[m]["datasets"].values()]) for m in mids]

    x_pos = np.arange(len(mids))
    w = 0.36
    bars1 = ax2.bar(x_pos - w / 2, fp32_vals, w, label="FP32 Tam Boyut", color="#3A7CA5", alpha=0.92)
    bars2 = ax2.bar(x_pos + w / 2, bin_vals, w, label="1-bit Binary (32× küçük)", color="#0B6E4F", alpha=0.92)

    for b1, b2 in zip(bars1, bars2):
        ax2.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 0.5, f"{b1.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 0.5, f"{b2.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{n}\n({s:.0f} doc/s)" for n, s in zip(short_names, speeds)], fontsize=8.2)
    ax2.set_ylim(55, 86.2)
    ax2.set_ylabel("Ort. nDCG@10 (%)")
    ax2.set_title("B. FP32 vs. 1-bit Binary Doğruluk & A100 Hızı")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("BILGEM-AI/Bilge-embedding-1B — Kurumsal Türkçe RAG Sıkıştırma ve Maliyet Analizi (A100 BF16)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGS / "chart1_bilge_embed_compression.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_chart2_embed_longctx() -> Path | None:
    p = REPORTS / "bilge_embed_longctx_v2.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    models = d.get("models", {})
    if not models:
        return None

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    keys = ["unpadded", "512", "1024", "2048", "4096", "8192", "16384"]
    xlabels = ["Paragraf\n(~120 tok)", "512", "1K", "2K", "4K", "8K", "16K"]
    colors = {
        "BILGEM-AI/Bilge-embedding-1B": ("#0B6E4F", "Bilge-embedding-1B (131K ctx)", 2.8, "o"),
        "Qwen/Qwen3-Embedding-4B": ("#2B59C3", "Qwen3-Embedding-4B (32K ctx)", 2.0, "s"),
        "BAAI/bge-m3": ("#7570B3", "bge-m3 (8K ctx)", 1.9, "^"),
        "intfloat/multilingual-e5-large-instruct": ("#D95F02", "e5-large-instruct (512 ctx)", 1.7, "D"),
        "Qwen/Qwen3-Embedding-0.6B": ("#888888", "Qwen3-Embedding-0.6B (32K ctx)", 1.6, "v"),
    }
    xs = np.arange(len(keys))
    for mid, (col, lab, lw, mk) in colors.items():
        m = models.get(mid, {})
        if m.get("status") != "ok":
            continue
        ys = [m["lengths"][k]["overall"]["ndcg_at_10"] for k in keys]
        ax.plot(xs, ys, color=col, linewidth=lw, marker=mk, markersize=6, label=lab)
        if "Bilge" in mid:
            for xi, yi in zip(xs, ys):
                dy = -3.8 if yi < 10 else 2.2
                ax.text(xi, yi + dy, f"{yi:.1f}", ha="center", fontsize=8.2, fontweight="bold", color=col)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel("Belge Uzunluğu (Bilge Token Sayısı — 100 Türkçe Belge Havuzu, Baş/Orta/Son İğne)")
    ax.set_ylabel("nDCG@10 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Uzun Türkçe Belge Retrieval Dayanıklılığı (Belebele Paragrafı + Vikipedi Samanlığı)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out = FIGS / "chart2_bilge_embed_longctx.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_chart3_translate() -> Path | None:
    p = REPORTS / "bilge27b_translate_full_eval.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    models = d.get("models", {})
    valid = [m for m in models.values() if m.get("gen_status") == "ok"]
    if not valid:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    splits = ["flores_en_tr", "flores_tr_en", "ntrex_en_tr", "ntrex_tr_en", "longpara_en_tr", "longpara_tr_en"]
    slabels = ["FLORES\nEN→TR", "FLORES\nTR→EN", "NTREX\nEN→TR", "NTREX\nTR→EN", "Uzun Parag.\nEN→TR", "Uzun Parag.\nTR→EN"]
    palette = ["#0B6E4F", "#2B59C3", "#D95F02", "#7570B3"]
    short = {
        "BILGEM-AI/Bilge-gemma3-27b-translate": "Bilge-27B-translate",
        "unsloth/gemma-3-27b-it": "Gemma-3-27B-it (taban)",
        "Qwen/Qwen3-14B": "Qwen3-14B",
        "facebook/nllb-200-3.3B": "NLLB-200-3.3B",
    }

    has_comet = all("comet_da" in m["splits"]["flores_en_tr"] for m in valid)
    metric_key = "comet_da" if has_comet else "chrf_pp"
    metric_label = "COMET-DA (wmt22-comet-da, ×100)" if has_comet else "chrF++"

    x = np.arange(len(splits))
    w = 0.8 / len(valid)
    for idx, m in enumerate(valid):
        vals = [m["splits"][s].get(metric_key, 0.0) for s in splits]
        offset = (idx - (len(valid) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, w, label=short.get(m["model"], m["model"]), color=palette[idx % len(palette)], alpha=0.92)
        if idx == 0:
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=palette[0])

    ax1.set_xticks(x)
    ax1.set_xticklabels(slabels, fontsize=8.5)
    ymin = 70 if has_comet else 35
    ax1.set_ylim(ymin, 100 if has_comet else 76)
    ax1.set_ylabel(metric_label)
    ax1.set_title(f"A. Çift Yönlü EN↔TR Çeviri Kalitesi ({metric_label})")
    ax1.legend(loc="upper right", ncol=2, fontsize=8, frameon=True)

    # Right panel: Long-Paragraph BLEU & Severe Omission Failure Rate (NLLB collapse vs Bilge-27B stability)
    m_names = [short.get(m["model"], m["model"]) for m in valid]
    lp_en_bleu = [m["splits"]["longpara_en_tr"]["bleu"] for m in valid]
    lp_tr_bleu = [m["splits"]["longpara_tr_en"]["bleu"] for m in valid]
    lp_omit = [max(m["splits"]["longpara_en_tr"]["severe_omission_pct"], m["splits"]["longpara_tr_en"]["severe_omission_pct"]) for m in valid]
    x2 = np.arange(len(valid))
    b1 = ax2.bar(x2 - 0.18, lp_en_bleu, 0.35, label="Uzun Paragraf EN→TR BLEU", color="#3A7CA5", alpha=0.92)
    b2 = ax2.bar(x2 + 0.18, lp_tr_bleu, 0.35, label="Uzun Paragraf TR→EN BLEU", color="#0B6E4F", alpha=0.92)
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
    for xi, om in zip(x2, lp_omit):
        lbl = f"Atlama: {om:.0f}%" if om > 0 else "Atlama: 0%"
        col = "#C0392B" if om >= 5 else "#0B6E4F"
        ax2.text(xi, 1.5, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": col, "alpha": 0.9})
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, fontsize=8, rotation=10)
    ax2.set_ylim(0, 41)
    ax2.set_ylabel("BLEU")
    ax2.set_title("B. Uzun 5-Cümlelik Paragraf Kalitesi ve Atlama Oranı")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("BILGEM-AI/Bilge-gemma3-27b-translate — Çift Yönlü EN↔TR & Kurumsal Sadakat Denetimi", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGS / "chart3_bilge27b_translate.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_chart4_zeroforget() -> Path | None:
    p_zf = REPORTS / "bilge9b_zeroforget_sft.json"
    p_comm = REPORTS / "bilge9b_community_finetunes_bf16.json"
    if not p_zf.exists() or not p_comm.exists():
        return None
    zf = json.loads(p_zf.read_text(encoding="utf-8"))
    comm = json.loads(p_comm.read_text(encoding="utf-8"))
    recipes = zf.get("part2_recipes", {})
    if not any(v.get("status") == "ok" for v in recipes.values()):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Panel A: Hellaswag-TR acc_norm (Retention) vs IFEval_tr prompt-strict across 7 community models + 4 recipes
    base_hs = 66.15
    ax1.axvline(base_hs, color="#444444", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.text(base_hs - 0.15, 67.5, "Taban HS\n(%66.15)", ha="right", va="top", fontsize=7.8, color="#444444", fontweight="bold")
    ax1.axvspan(57.5, base_hs, color="#FDECEA", alpha=0.35, zorder=0)
    ax1.axvspan(base_hs, 68.2, color="#EBF7F2", alpha=0.45, zorder=0)

    comm_pts = []
    prev_ife = zf.get("part1_prev_community_ifeval", {})
    short_map = {
        "merterbak/Kivilcim-Bilge-9B-Instruct-TR": ("Kivilcim", (0.2, -1.8)),
        "DenizDius/Bilge-9B-Talimat": ("Talimat", (0.2, 0.8)),
        "AlperKTS/KTS-Bilge-9B-Reasoning": ("KTS-Reason", (-1.5, 1.8)),
        "AlperKTS/KTS-Bilge-9B-Sohbet": ("KTS-Sohbet", (-1.5, -2.8)),
        "tekneenes/RaceOfTech-Bilge-9B-Instruct-v2.2": ("RaceOfTech", (0.2, 1.0)),
        "mesutfelat/Kervan-Bilge-9B-Instruct": ("Kervan", (0.25, -0.5)),
        "ardacik/Bitig-Bilge-9B-Instruct-Tools": ("Bitig-Tools", (0.2, -2.5)),
    }
    for mid, m in comm.get("models", {}).items():
        if m.get("status") == "ok" and mid in prev_ife and prev_ife[mid].get("status") == "ok":
            hs = m["results"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0
            ife = prev_ife[mid]["prompt_strict_acc"]
            comm_pts.append((mid, hs, ife))
    for mid, m in zf.get("part1_new_community_full", {}).items():
        if m.get("status") == "ok":
            hs = m["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0
            ife = m["ifeval_tr"]["prompt_strict_acc"]
            comm_pts.append((mid, hs, ife))

    ax1.scatter([x[1] for x in comm_pts], [x[2] for x in comm_pts], color="#D95F02", s=85, zorder=5, edgecolors="white", linewidth=0.8, label="7 Topluluk İnce Ayarı (BF16)")
    for mid, hs, ife in comm_pts:
        sname, (dx, dy) = short_map.get(mid, (mid.split("/")[-1], (0.2, 0.8)))
        ax1.annotate(sname, (hs, ife), xytext=(hs + dx, ife + dy), fontsize=8, color="#A84300", fontweight="bold")

    rec_meta = [
        ("recipe_a_full_loss", "Reçete A", (-0.85, -3.2)),
        ("recipe_b_assistant_only", "Reçete B", (-1.5, 1.4)),
        ("recipe_c_assistant_plus_20pct_replay", "Reçete C", (0.15, 1.3)),
        ("recipe_d_recipe_c_wiseft_0.7", "Reçete D (WiSE-FT)", (-2.2, 1.8)),
    ]
    r_pts = []
    for rkey, rlab, off in rec_meta:
        m = recipes.get(rkey, {})
        if m.get("status") == "ok":
            hs = m["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0
            ife = m["ifeval_tr"]["prompt_strict_acc"]
            r_pts.append((rlab, hs, ife, off))

    ax1.scatter([x[1] for x in r_pts], [x[2] for x in r_pts], color="#0B6E4F", marker="D", s=95, zorder=6, edgecolors="white", linewidth=0.8, label="Kontrollü Sıfır-Unutma Reçeteleri (LoRA)")
    for rlab, hs, ife, (dx, dy) in r_pts:
        ax1.annotate(rlab, (hs, ife), xytext=(hs + dx, ife + dy), fontsize=8, color="#0B6E4F", fontweight="bold")

    ax1.set_xlim(57.8, 68.5)
    ax1.set_ylim(17, 71)
    ax1.set_xlabel("Hellaswag-TR acc_norm (%) — Sağda Unutma Yok")
    ax1.set_ylabel("Türkçe IFEval_tr Prompt-Strict Doğruluk (%)")
    ax1.set_title("A. 7 Topluluk Modeli vs. Sıfır-Unutma SFT Sınırı")
    ax1.legend(loc="lower left", fontsize=8, frameon=True)

    # Panel B: Step-by-step Controlled Ablation across 4 key metrics
    stages = [
        ("Taban\nBilge-9B", 66.15, 57.77, 39.89, 0.0),
        ("Reçete A\nFull Loss", recipes["recipe_a_full_loss"]["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0, recipes["recipe_a_full_loss"]["lm_eval"]["bilge_gsm8k_tr"]["exact_match,strict-match"] * 100.0, recipes["recipe_a_full_loss"]["turkishmmlu"]["0shot"]["overall_acc_pct"], recipes["recipe_a_full_loss"]["ifeval_tr"]["prompt_strict_acc"]),
        ("Reçete B\nAsistan-Only", recipes["recipe_b_assistant_only"]["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0, recipes["recipe_b_assistant_only"]["lm_eval"]["bilge_gsm8k_tr"]["exact_match,strict-match"] * 100.0, recipes["recipe_b_assistant_only"]["turkishmmlu"]["0shot"]["overall_acc_pct"], recipes["recipe_b_assistant_only"]["ifeval_tr"]["prompt_strict_acc"]),
        ("Reçete C\n+%20 Replay", recipes["recipe_c_assistant_plus_20pct_replay"]["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0, recipes["recipe_c_assistant_plus_20pct_replay"]["lm_eval"]["bilge_gsm8k_tr"]["exact_match,strict-match"] * 100.0, recipes["recipe_c_assistant_plus_20pct_replay"]["turkishmmlu"]["0shot"]["overall_acc_pct"], recipes["recipe_c_assistant_plus_20pct_replay"]["ifeval_tr"]["prompt_strict_acc"]),
        ("Reçete D\nWiSE-FT 0.7", recipes["recipe_d_recipe_c_wiseft_0.7"]["lm_eval"]["bilge_hellaswag_tr"]["acc_norm,none"] * 100.0, recipes["recipe_d_recipe_c_wiseft_0.7"]["lm_eval"]["bilge_gsm8k_tr"]["exact_match,strict-match"] * 100.0, recipes["recipe_d_recipe_c_wiseft_0.7"]["turkishmmlu"]["0shot"]["overall_acc_pct"], recipes["recipe_d_recipe_c_wiseft_0.7"]["ifeval_tr"]["prompt_strict_acc"]),
    ]
    x = np.arange(len(stages))
    w = 0.20
    metrics = [
        ("Hellaswag-TR (norm)", [s[1] for s in stages], "#0B6E4F"),
        ("GSM8K-TR (5s)", [s[2] for s in stages], "#2B59C3"),
        ("TurkishMMLU (0s)", [s[3] for s in stages], "#D95F02"),
        ("IFEval_tr (strict)", [s[4] for s in stages], "#7570B3"),
    ]
    for idx, (mlab, vals, col) in enumerate(metrics):
        off = (idx - 1.5) * w
        bars = ax2.bar(x + off, vals, w, label=mlab, color=col, alpha=0.92)
        for bi, b in enumerate(bars):
            if b.get_height() > 0:
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in stages], fontsize=8.2)
    ax2.set_ylim(0, 79)
    ax2.set_ylabel("Doğruluk (%)")
    ax2.set_title("B. Kontrollü SFT Ablasyonu (Aynı 3.2K Veri, BF16 LoRA r=32)")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True)

    fig.suptitle("BILGEM-AI/Bilge-9B-base — 7 Topluluk Modeli İncelemesi ve Sıfır-Unutmalı SFT Reçete Ablasyonu", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGS / "chart4_bilge9b_zeroforget_pareto.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (build_chart1_embed_compression, build_chart2_embed_longctx, build_chart3_translate, build_chart4_zeroforget):
        res = fn()
        print(f"{fn.__name__}: {res}")


if __name__ == "__main__":
    main()
