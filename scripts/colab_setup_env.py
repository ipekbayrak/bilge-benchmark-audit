#!/usr/bin/env python3
"""Colab VM environment bootstrap + Bilge-9B-base tokenizer & Turkish diagnostic."""
import json
import os
import subprocess
import sys
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "/tmp/bilge_setup_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=== 1. Installing required packages via uv/pip (transformers>=5, lm-eval, datasets, accelerate) ===")
pkgs = [
    "transformers>=5.0.0",
    "accelerate>=1.0.0",
    "datasets>=3.0.0",
    "lm-eval>=0.4.8",
    "huggingface_hub>=0.28.0",
    "sentencepiece",
    "protobuf",
]
uv_check = subprocess.run(["which", "uv"], capture_output=True, text=True)
if uv_check.returncode == 0:
    subprocess.run(["uv", "pip", "install", "--system", "-q", "-U", *pkgs], check=True)
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

import torch
import transformers
import lm_eval
from huggingface_hub import HfApi
from transformers import AutoTokenizer, GenerationConfig

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram_gb = (
    round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    if torch.cuda.is_available()
    else 0.0
)
bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

print(f"GPU: {gpu_name} ({vram_gb} GB VRAM, bf16={bf16_ok})")
print(f"torch={torch.__version__} | transformers={transformers.__version__} | lm_eval={lm_eval.__version__}")

MODEL_ID = "BILGEM-AI/Bilge-9B-base"
info = HfApi().model_info(MODEL_ID)
print(f"HF Access OK: {info.id} @ {info.sha[:12]}")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
raw_ids = tok("Merhaba dünya", add_special_tokens=True)["input_ids"]
with_bos_ids = tok(f"{tok.bos_token or ''}Merhaba dünya", add_special_tokens=True)["input_ids"]
double_bos = (
    tok.bos_token_id is not None
    and len(with_bos_ids) >= 2
    and with_bos_ids[0] == with_bos_ids[1] == tok.bos_token_id
)

samples = [
    "Türkiye Cumhuriyetinin başkenti Ankaradır ve İstanbul en kalabalık şehridir.",
    "Çekoslovakyalılaştıramadıklarımızdan mısınız? Iğdır, Şanlıurfa, Ağrı, Ödemiş, Ürgüp.",
    "6502 sayılı Tüketicinin Korunması Hakkında Kanun uyarınca cayma hakkı on dört gündür.",
    "Bir sepette 12,5 kg elma ve 3.450 gram armut varsa toplam ağırlık kaç gramdır?",
    "Yapay zekâ destekli açık ağırlıklı dil modelleri kurumların veri egemenliğini güçlendirir.",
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

gcfg = GenerationConfig.from_pretrained(MODEL_ID)
report = {
    "hardware": {"gpu": gpu_name, "vram_gb": vram_gb, "bf16": bf16_ok},
    "versions": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "lm_eval": lm_eval.__version__,
    },
    "model": {"id": MODEL_ID, "sha": info.sha},
    "tokenizer": {
        "class": type(tok).__name__,
        "vocab_size": tok.vocab_size,
        "bos_token": tok.bos_token,
        "bos_token_id": tok.bos_token_id,
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "add_special_tokens_true_sample": raw_ids[:6],
        "double_bos_risk": double_bos,
        "samples": tok_report,
    },
    "generation_config": {
        "do_sample": getattr(gcfg, "do_sample", None),
        "temperature": getattr(gcfg, "temperature", None),
        "top_p": getattr(gcfg, "top_p", None),
        "repetition_penalty": getattr(gcfg, "repetition_penalty", None),
    },
}

out_file = OUT_DIR / "env_and_tokenizer_diagnostic.json"
out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved diagnostic ->", out_file)
print("Summary avg tok/word:", round(sum(r["tokens_per_word"] for r in tok_report) / len(tok_report), 3), "| double_bos_risk:", double_bos)
