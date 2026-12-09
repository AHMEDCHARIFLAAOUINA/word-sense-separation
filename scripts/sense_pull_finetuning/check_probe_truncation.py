"""Count probe sentences whose target token lies beyond the probe's input length (read-only, no GPU, no model).

FixedSenseProbe finds the target with max_length=128 but runs the model with max_length=64 and then takes
min(token, length - 1). A target at position >= 64 would therefore be replaced by the last input token.
This script rebuilds the probe exactly as in the paper and counts such cases for each fine-tuned model.

    python scripts/sense_pull_finetuning/check_probe_truncation.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer  # noqa: E402
from src.models.hf_loader import MODEL_PATHS  # noqa: E402
from src.finetune.sense_probe import FixedSenseProbe  # noqa: E402

MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]

for m in MODELS:
    tok = AutoTokenizer.from_pretrained(MODEL_PATHS[m], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    probe = FixedSenseProbe(tok, "cpu")
    n, bad, words = 0, 0, set()
    longest = 0
    for w, b in zip(probe.words, probe.batches):
        for x in b:
            n += 1
            longest = max(longest, x["token"])
            if x["token"] >= probe.max_length:
                bad += 1
                words.add(w)
    print(f"{m:13s} sentences {n}  target index >= {probe.max_length}: {bad}  in words: {sorted(words)}  "
          f"largest target index: {longest}", flush=True)
