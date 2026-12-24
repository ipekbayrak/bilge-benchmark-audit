#!/usr/bin/env python3
"""Generate the self-contained Google Colab Pro+ evaluation notebook for Bilge-9B-base."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "lm_eval_tasks" / "bilge_tr"
NB_PATH = ROOT / "notebooks" / "bilge_9b_eval_colab.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def main() -> None:
    task_files = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted(TASKS_DIR.iterdir())
        if p.is_file()
    }

    write_tasks_code = (
        "from pathlib import Path\n\n"
        'TASK_DIR = Path("/content/bilge_eval/lm_eval_tasks/bilge_tr")\n'
        "TASK_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        f"TASK_FILES = {json.dumps(task_files, ensure_ascii=False, indent=2)}\n\n"
        "for fname, content in TASK_FILES.items():\n"
        '    (TASK_DIR / fname).write_text(content, encoding="utf-8")\n\n'
        'print("Yazilan lm-eval gorev dosyalari:", sorted(p.name for p in TASK_DIR.iterdir()))\n'
    )

    cells = [
        md(
            """# BİLGE-9B-base — Resmî Türkçe Benchmark & Teknik Tanı Paketi (Colab Pro+)

Bu defter, **TÜBİTAK BİLGEM** tarafından yayınlanan `BILGEM-AI/Bilge-9B-base` temel modeli ve 4 resmî Türkçe değerlendirme veri seti için tekrarlanabilir ölçüm ve teknik tanı aracıdır:

- `BILGEM-AI/ARC-Challenge-TR` (1.172 test sorusu)
- `BILGEM-AI/Hellaswag-TR` (1.554 validation sorusu)
- `BILGEM-AI/PIQA-TR` (1.838 validation sorusu)
- `BILGEM-AI/GSM8K-TR` (1.319 test sorusu, 5-shot)

**Ön Koşullar (2 dakika):**
1. [huggingface.co/BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) sayfasında **Bilge Topluluk Lisansı** koşullarını onaylayın.
2. [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) üzerinden bir **Read** token oluşturun.
3. Colab sol menüdeki **Secrets (anahtar simgesi)** kısmına `HF_TOKEN` adıyla ekleyin ve **Notebook access** anahtarını açın.
4. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → A100 veya L4 GPU** seçin.

> *Built with Bilge / Bilge ile geliştirilmiştir.* Bu çalışma bağımsız bir topluluk katkısıdır; TÜBİTAK BİLGEM ile resmî bir bağı yoktur."""
        ),
        md("## 1. Ortam Kontrolü, GPU Algılama ve Paket Kurulumu"),
        code(
            """import os
import torch

assert torch.cuda.is_available(), "GPU bulunamadi! Calisma zamani turunu A100 veya L4 olarak degistirin."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = torch.cuda.is_bf16_supported()

print(f"GPU  : {gpu_name}")
print(f"VRAM : {vram_gb:.1f} GB")
print(f"BF16 : {bf16_ok}")

if vram_gb >= 22 and bf16_ok:
    DTYPE_MODE = "bfloat16"
    LOAD_IN_4BIT = False
    print("-> Tam BF16 modunda calisilacak (resmi degerlendirme hassasiyeti).")
else:
    DTYPE_MODE = "float16"
    LOAD_IN_4BIT = True
    print("-> VRAM < 22 GB veya BF16 yok; 4-bit NF4 modunda calisilacak.")
"""
        ),
        code(
            """!pip install -q -U "transformers>=5.0.0" "accelerate>=1.0.0" "datasets>=3.0.0" "lm-eval>=0.4.8" "huggingface_hub>=0.28.0" "bitsandbytes>=0.45.0" "sentencepiece" "protobuf"
import transformers
import lm_eval

print("transformers:", transformers.__version__)
print("lm_eval     :", lm_eval.__version__)
"""
        ),
        md("## 2. Google Drive Bağlantısı ve Hugging Face Girişi"),
        code(
            """import os
from pathlib import Path
from google.colab import drive, userdata
from huggingface_hub import login, HfApi

drive.mount("/content/drive", force_remount=False)
OUT_DIR = Path("/content/drive/MyDrive/bilge_eval_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Sonuc klasoru:", OUT_DIR)

hf_token = userdata.get("HF_TOKEN")
assert hf_token, "Colab Secrets icinde HF_TOKEN bulunamadi! Sol menudeki anahtar simgesinden ekleyin."
os.environ["HF_TOKEN"] = hf_token
login(token=hf_token, add_to_git_credential=False)

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
info = HfApi().model_info(MODEL_ID)
print(f"Erisim dogrulandi: {info.id} (revizyon: {info.sha[:12]})")
"""
        ),
        md("## 3. BİLGE `lm-evaluation-harness` Görev Paketini Oluştur"),
        code(write_tasks_code),
        md("## 4. Tokenizer, Özel Token ve Türkçe Verimlilik Tanısı"),
        code(
            """import json
from transformers import AutoTokenizer, GenerationConfig

tok = AutoTokenizer.from_pretrained(MODEL_ID)
print("=== Tokenizer Ozeti ===")
print("vocab_size   :", tok.vocab_size)
print("bos_token    :", repr(tok.bos_token), "id:", tok.bos_token_id)
print("eos_token    :", repr(tok.eos_token), "id:", tok.eos_token_id)
print("pad_token    :", repr(tok.pad_token), "id:", tok.pad_token_id)
print("chat_template:", "VAR" if getattr(tok, "chat_template", None) else "YOK (base model)")

raw_ids = tok("Merhaba dünya", add_special_tokens=True)["input_ids"]
with_bos_ids = tok(f"{tok.bos_token or ''}Merhaba dünya", add_special_tokens=True)["input_ids"]
double_bos = (
    tok.bos_token_id is not None
    and len(with_bos_ids) >= 2
    and with_bos_ids[0] == with_bos_ids[1] == tok.bos_token_id
)
print("add_special_tokens=True ilk tokenlar:", raw_ids[:5])
print("Metinde zaten BOS varsa ilk tokenlar:", with_bos_ids[:5])
print("Cift BOS riski tespit edildi mi?    :", double_bos)

samples = [
    "Türkiye Cumhuriyetinin başkenti Ankaradır ve İstanbul en kalabalık şehridir.",
    "Çekoslovakyalılaştıramadıklarımızdan mısınız? Iğdır, Şanlıurfa, Ağrı, Ödemiş, Ürgüp.",
    "6502 sayılı Tüketicinin Korunması Hakkında Kanun uyarınca cayma hakkı on dört gündür.",
    "Bir sepette 12,5 kg elma ve 3.450 gram armut varsa toplam ağırlık kaç gramdır?",
]

tok_report = []
for s in samples:
    ids = tok(s, add_special_tokens=False)["input_ids"]
    decoded = tok.decode(ids, skip_special_tokens=False)
    words = s.split()
    tok_report.append({
        "text": s,
        "words": len(words),
        "tokens": len(ids),
        "tokens_per_word": round(len(ids) / len(words), 3),
        "chars_per_token": round(len(s) / len(ids), 3),
        "exact_roundtrip": decoded == s,
    })

print("\\n=== Turkce Verimlilik & Round-Trip ===")
for r in tok_report:
    print(
        f"  tok/kelime={r['tokens_per_word']:.2f} | kar/tok={r['chars_per_token']:.2f} "
        f"| roundtrip={r['exact_roundtrip']} | {r['text'][:55]}..."
    )

gen_cfg_summary = {}
try:
    gcfg = GenerationConfig.from_pretrained(MODEL_ID)
    gen_cfg_summary = {
        "repetition_penalty": getattr(gcfg, "repetition_penalty", None),
        "temperature": getattr(gcfg, "temperature", None),
        "top_p": getattr(gcfg, "top_p", None),
    }
    print("\\n=== generation_config.json ===")
    print(gen_cfg_summary)
except Exception as e:
    print("generation_config okunamadi:", e)

(OUT_DIR / "tokenizer_diagnostic.json").write_text(
    json.dumps({
        "model_id": MODEL_ID,
        "vocab_size": tok.vocab_size,
        "bos_token": tok.bos_token,
        "eos_token": tok.eos_token,
        "pad_token": tok.pad_token,
        "double_bos_risk": double_bos,
        "generation_config": gen_cfg_summary,
        "samples": tok_report,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
"""
        ),
        md(
            """## 5. Hızlı Doğrulama Koşusu (Smoke Test · `--limit 20`)

Tam değerlendirmeden önce tüm 4 görevin (`ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`, `GSM8K-TR`) hatasız çalıştığını ~1–2 dakikada doğrular."""
        ),
        code(
            """import shlex
import subprocess

model_args = f"pretrained={MODEL_ID},dtype={DTYPE_MODE},trust_remote_code=False"
if LOAD_IN_4BIT:
    model_args += ",load_in_4bit=True"

smoke_cmd = (
    f"lm_eval --model hf "
    f"--model_args {shlex.quote(model_args)} "
    f"--include_path /content/bilge_eval/lm_eval_tasks/bilge_tr "
    f"--tasks bilge_arc_challenge_tr,bilge_hellaswag_tr,bilge_piqa_tr,bilge_gsm8k_tr "
    f"--batch_size auto "
    f"--limit 20 "
    f"--output_path {shlex.quote(str(OUT_DIR / 'smoke_test'))}"
)
print("Calistiriliyor:\\n", smoke_cmd)
subprocess.run(smoke_cmd, shell=True, check=True)
"""
        ),
        md(
            """## 6. Tam Resmî Değerlendirme (Full Evaluation)

> **Not:** A100 GPU'da çoktan seçmeli 3 benchmark (~4.564 soru) genellikle **5–10 dakika**, 5-shot üretimsel `GSM8K-TR` (1.319 soru) **15–30 dakika** sürer. Her aşama tamamlandıkça sonuçlar ve örnek bazlı kayıtlar Google Drive'a yazılır."""
        ),
        code(
            """import shlex
import subprocess

model_args = f"pretrained={MODEL_ID},dtype={DTYPE_MODE},trust_remote_code=False"
if LOAD_IN_4BIT:
    model_args += ",load_in_4bit=True"

mc_cmd = (
    f"lm_eval --model hf "
    f"--model_args {shlex.quote(model_args)} "
    f"--include_path /content/bilge_eval/lm_eval_tasks/bilge_tr "
    f"--tasks bilge_arc_challenge_tr,bilge_hellaswag_tr,bilge_piqa_tr "
    f"--num_fewshot 0 "
    f"--batch_size auto "
    f"--log_samples "
    f"--output_path {shlex.quote(str(OUT_DIR / 'full_mc_0shot'))}"
)
print("Asama A (MC 0-shot):\\n", mc_cmd)
subprocess.run(mc_cmd, shell=True, check=True)
"""
        ),
        code(
            """import shlex
import subprocess

model_args = f"pretrained={MODEL_ID},dtype={DTYPE_MODE},trust_remote_code=False"
if LOAD_IN_4BIT:
    model_args += ",load_in_4bit=True"

gsm_cmd = (
    f"lm_eval --model hf "
    f"--model_args {shlex.quote(model_args)} "
    f"--include_path /content/bilge_eval/lm_eval_tasks/bilge_tr "
    f"--tasks bilge_gsm8k_tr "
    f"--num_fewshot 5 "
    f"--batch_size auto "
    f"--log_samples "
    f"--output_path {shlex.quote(str(OUT_DIR / 'full_gsm8k_5shot'))}"
)
print("Asama B (GSM8K-TR 5-shot):\\n", gsm_cmd)
subprocess.run(gsm_cmd, shell=True, check=True)
"""
        ),
        md(
            """## 7. Denetim Odaklı Sonuç Analizi ve Paylaşıma Hazır Rapor Üretimi

Bu hücre, Google Drive'a kaydedilen `lm-eval` sonuçlarını ve örnek bazlı kayıtları (`samples_*.jsonl`) okuyarak:
1. 4 resmî benchmark için özet tabloyu çıkarır,
2. Veri denetiminde tespit edilen hatalı sorularda (`Hellaswag-TR` `tr_hellaswag-validation-0508` ve `PIQA-TR` `validation[875]`) modelin nasıl skorlandığını doğrular,
3. **Ham skor vs. Temizlenmiş alt küme skoru** karşılaştırmasını hesaplayıp `colab_eval_summary.md` olarak Drive'a kaydeder."""
        ),
        code(
            """import json
from pathlib import Path

def latest_json(folder: Path):
    files = sorted(folder.rglob("results_*.json"))
    return files[-1] if files else None

def latest_samples(folder: Path, task_name: str):
    files = sorted(folder.rglob(f"samples_{task_name}_*.jsonl"))
    return files[-1] if files else None

mc_res_file = latest_json(OUT_DIR / "full_mc_0shot")
gsm_res_file = latest_json(OUT_DIR / "full_gsm8k_5shot")

combined_results = {}
for f in [mc_res_file, gsm_res_file]:
    if f and f.exists():
        data = json.loads(f.read_text(encoding="utf-8"))
        combined_results.update(data.get("results", {}))

lines = [
    f"# BİLGE-9B-base Resmî Benchmark Değerlendirme Özeti ({DTYPE_MODE})",
    "",
    f"- **Model:** `{MODEL_ID}`",
    f"- **Donanım:** `{gpu_name}` (`{vram_gb:.1f} GB VRAM`, `{DTYPE_MODE}`)",
    "",
    "| Görev | Metrik 1 | Metrik 2 |",
    "|---|---|---|",
]

for tname in ["bilge_arc_challenge_tr", "bilge_hellaswag_tr", "bilge_piqa_tr", "bilge_gsm8k_tr"]:
    r = combined_results.get(tname)
    if not r:
        lines.append(f"| `{tname}` | *(henüz çalıştırılmadı)* | - |")
        continue
    if tname == "bilge_gsm8k_tr":
        s_em = r.get("exact_match,strict-match", r.get("exact_match,none"))
        f_em = r.get("exact_match,flexible-extract")
        m1 = f"strict-match: {s_em*100:.2f}%" if isinstance(s_em, (int, float)) else "-"
        m2 = f"flexible-extract: {f_em*100:.2f}%" if isinstance(f_em, (int, float)) else "-"
        lines.append(f"| `{tname}` | {m1} | {m2} |")
    else:
        acc = r.get("acc,none")
        acc_n = r.get("acc_norm,none")
        m1 = f"acc: {acc*100:.2f}%" if isinstance(acc, (int, float)) else "-"
        m2 = f"acc_norm: {acc_n*100:.2f}%" if isinstance(acc_n, (int, float)) else "-"
        lines.append(f"| `{tname}` | {m1} | {m2} |")

lines.append("")
lines.append("## Veri Kalitesi Hatalarının Gerçek Skorlara Etkisi")

hs_defective_ids = {
    "tr_hellaswag-validation-0508",
    "tr_hellaswag-validation-0131",
    "tr_hellaswag-validation-1274",
}
hs_dup_ids = {
    "tr_hellaswag-validation-0441", "tr_hellaswag-validation-0447", "tr_hellaswag-validation-0454",
    "tr_hellaswag-validation-0455", "tr_hellaswag-validation-0528", "tr_hellaswag-validation-0621",
    "tr_hellaswag-validation-0738", "tr_hellaswag-validation-1251", "tr_hellaswag-validation-1317",
    "tr_hellaswag-validation-1421", "tr_hellaswag-validation-1423",
}
hs_samples_file = latest_samples(OUT_DIR / "full_mc_0shot", "bilge_hellaswag_tr")
if hs_samples_file:
    hs_rows = [json.loads(l) for l in hs_samples_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_acc = sum(r.get("acc", 0) for r in hs_rows) / len(hs_rows) * 100
    raw_acc_n = sum(r.get("acc_norm", 0) for r in hs_rows) / len(hs_rows) * 100
    clean_rows = [r for r in hs_rows if r.get("doc", {}).get("id") not in (hs_defective_ids | hs_dup_ids)]
    clean_acc = sum(r.get("acc", 0) for r in clean_rows) / len(clean_rows) * 100
    clean_acc_n = sum(r.get("acc_norm", 0) for r in clean_rows) / len(clean_rows) * 100
    bad508 = [r for r in hs_rows if r.get("doc", {}).get("id") == "tr_hellaswag-validation-0508"]
    lines.append(
        f"- **Hellaswag-TR Ham (n={len(hs_rows)}):** acc={raw_acc:.2f}%, acc_norm={raw_acc_n:.2f}% "
        f"(acc_norm - acc farki: {raw_acc_n - raw_acc:+.2f} puan)"
    )
    lines.append(
        f"- **Hellaswag-TR Temiz Alt Küme (n={len(clean_rows)}):** acc={clean_acc:.2f}%, acc_norm={clean_acc_n:.2f}%"
    )
    if bad508:
        lines.append(
            f"- `tr_hellaswag-validation-0508` (A==C gold çakışması) sonucu: "
            f"acc={bad508[0].get('acc')}, acc_norm={bad508[0].get('acc_norm')}"
        )

piqa_samples_file = latest_samples(OUT_DIR / "full_mc_0shot", "bilge_piqa_tr")
if piqa_samples_file:
    p_rows = [json.loads(l) for l in piqa_samples_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad875 = [r for r in p_rows if r.get("doc_id") == 875]
    if bad875:
        lines.append(
            f"- **PIQA-TR `validation[875]` (`sol1_tr == sol2_tr` çakışması) sonucu:** "
            f"acc={bad875[0].get('acc')}, acc_norm={bad875[0].get('acc_norm')}"
        )

summary_md = "\\n".join(lines) + "\\n"
summary_path = OUT_DIR / "colab_eval_summary.md"
summary_path.write_text(summary_md, encoding="utf-8")
print(summary_md)
print("Kaydedildi ->", summary_path)
"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "colab": {"provenance": [], "gpuType": "A100"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify JSON structure and Python syntax for every code cell
    loaded = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for i, c in enumerate(loaded["cells"]):
        if c["cell_type"] == "code":
            src = "".join(line for line in c["source"] if not line.lstrip().startswith("!"))
            ast.parse(src)
    print(f"[OK] Built & syntax-verified {NB_PATH} ({len(loaded['cells'])} cells)")


if __name__ == "__main__":
    main()
