"""Probe validation, stage 1 (GPU): extract and save the probe features of every run (no training, no scoring).

Uses the 28 Oct probe code unchanged (imported from linear_probe_adapters.py: word_states, layers_for), the same
50 held-out words (FixedSenseProbe) and all dataset sentences of each word, so the features are those the
28 Oct probe was trained on. Stage 2 (probe_validate_stats.py) scores them on the CPU.

Runs: 5 pretrained, the reference runs (seeds 0-2), the pull runs (last 4/8/10, seeds 0-2) and the qwen2.5-7b
DoRA reference and pull runs (seeds 0-2). Output (float16, one file per run):
    results/analysis/_finetune/probe_features/<run>.npz

    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/probe_features.py --models llama-3-8b
    python scripts/sense_pull_finetuning/probe_features.py --list
"""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import linear_probe_adapters as lp                      # noqa: E402  (28 Oct probe code, unchanged)
from src.finetune.sense_probe import FixedSenseProbe, WORD_DIR   # noqa: E402

MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
OUT = ROOT / "results/analysis/_finetune/probe_features"


def runs(models):
    for m in models:
        yield f"pretrained_{m}", m, None
        for v in ["baseline", "ta_pull", "ta_pull_last8", "ta_pull_last10", "dora_baseline", "dora_ta_pull"]:
            for s in range(3):
                n = f"final_gsm8k_full_{m}_{v}_s{s}"
                if (ROOT / "adapters" / n).is_dir():
                    yield n, m, ROOT / "adapters" / n


@torch.no_grad()
def extract(name, model_name, adapter):
    out = OUT / f"{name}.npz"
    if out.exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    tok, model = lp.load_model_and_tokenizer(model_name)[:2]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    device = next(model.parameters()).device
    words = FixedSenseProbe(tok, device).words
    layers = lp.layers_for(model.config.num_hidden_layers)
    save = {"words": np.array(words), "layers": np.array(layers)}
    hashes = []
    for k, w in enumerate(words):
        d = json.load(open(WORD_DIR / f"{w}.json"))
        keep, X = lp.word_states(model, tok, d["sentences"], d["target_word"], layers, device)
        save[f"y_{k}"] = np.array([d["labels"][i] for i in keep])
        for l in layers:
            save[f"X_{k}_{l}"] = X[l].astype(np.float16)
        hashes += [hashlib.sha1(f"{w}|{d['sentences'][i]}".encode()).hexdigest()[:16] for i in keep]
    save["hash_all"] = np.array(hashlib.sha1("".join(hashes).encode()).hexdigest())
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, **save)
    tmp.rename(out)
    print(f"{name}: {len(words)} words, {len(hashes)} sentences, layers {layers} -> {out}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    js = list(runs(a.models))
    todo = [j for j in js if not (OUT / f"{j[0]}.npz").exists()]
    print(f"{len(js)} runs, {len(todo)} to do", flush=True)
    if a.list:
        for n, m, ad in js:
            print(f"  {m:13s} {n}")
        return
    for n, m, ad in todo:
        extract(n, m, ad)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
