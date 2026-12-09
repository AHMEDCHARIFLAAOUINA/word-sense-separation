"""Experiment 1: can the sense of a held-out word still be read out of the fine-tuned models?

For every saved adapter (and the pretrained models as a reference), this script takes the 50 held-out
probe words of the paper (the same FixedSenseProbe words, never seen by the pull loss), extracts the
hidden state of the target word (first subword, as in Sep(l)) at the layers below, and trains a
cross-validated linear classifier per word and layer to predict the sense.

New file only: it imports the pipeline code without changing it and writes to a new folder,
    results/analysis/_finetune/linear_probe/<adapter>.csv
Existing outputs are skipped, so the script can be restarted.

Run from the pipeline root (semantic_thesis_pipeline/), one process per GPU:
    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/linear_probe_adapters.py --part 0 --parts 8
Smoke test (2 words, one adapter, nothing written to the final folder):
    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/linear_probe_adapters.py --test
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.models.hf_loader import load_model_and_tokenizer                   # noqa: E402  (unchanged)
from src.extraction.target_token_extractor import find_target_token_index   # noqa: E402  (unchanged)
from src.finetune.sense_probe import FixedSenseProbe, WORD_DIR              # noqa: E402  (unchanged)
from sklearn.linear_model import LogisticRegression                          # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score          # noqa: E402
from sklearn.pipeline import make_pipeline                                    # noqa: E402
from sklearn.preprocessing import StandardScaler                              # noqa: E402

ADAPTERS = ROOT / "adapters"
OUT = ROOT / "results/analysis/_finetune/linear_probe"
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
MAX_LEN = 128
BATCH = 16


def jobs():
    """(name, base model, adapter dir or None); pretrained models first."""
    out = [(f"pretrained_{m}", m, None) for m in MODELS]
    for d in sorted(ADAPTERS.iterdir()):
        mm = re.match(r"final_gsm8k_full_(.+?)_(baseline|ta_pull(?:_last\d+)?)_s(\d+)$", d.name)
        if mm and mm.group(1) in MODELS:
            out.append((d.name, mm.group(1), d))
    return out


def layers_for(n_layers):
    """The last 10 blocks (covers every regularised setting) and the middle block."""
    return sorted(set(range(n_layers - 9, n_layers + 1)) | {n_layers // 2})


@torch.no_grad()
def word_states(model, tok, sentences, target, layers, device):
    idx = [find_target_token_index(tok, s, target, MAX_LEN) for s in sentences]
    keep = [i for i, (t, ok) in enumerate(idx) if t is not None and ok and t < MAX_LEN]
    sents = [sentences[i] for i in keep]
    pos = [idx[i][0] for i in keep]
    feats = {l: [] for l in layers}
    for b in range(0, len(sents), BATCH):
        enc = tok(sents[b:b + BATCH], padding=True, truncation=True, max_length=MAX_LEN,
                  return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True, return_dict=True)
        p = torch.tensor(pos[b:b + BATCH], device=device)
        r = torch.arange(len(p), device=device)
        for l in layers:
            feats[l].append(out.hidden_states[l][r, p].float().cpu())
        del out
    return keep, {l: torch.cat(v).numpy() for l, v in feats.items()}


def score(X, y, seed=0):
    """Cross-validated accuracy of the same linear classifier as the context baseline of Sec. 3
    (standardised features, logistic regression); folds = min(5, size of the smaller sense)."""
    k = min(5, int(min(np.unique(y, return_counts=True)[1])))
    if k < 2 or len(set(y)) < 2:
        return float("nan"), float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    s = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(s.mean()), float(s.std())


def cos_sep(X, y):
    Z = F.normalize(torch.tensor(X), dim=-1)
    C = Z @ Z.T
    y = np.asarray(y)
    same = torch.from_numpy(y[:, None] == y[None, :])   # labels are sense strings
    eye = torch.eye(len(y), dtype=torch.bool)
    return float(C[same & ~eye].mean() - C[~same].mean())


def run(name, model_name, adapter, n_words=None, out_dir=OUT):
    out = out_dir / f"{name}.csv"
    if out.exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    tok, model = load_model_and_tokenizer(model_name)[:2]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    device = next(model.parameters()).device
    probe_words = FixedSenseProbe(tok, device).words      # the paper's 50 held-out words
    if n_words:
        probe_words = probe_words[:n_words]
    layers = layers_for(model.config.num_hidden_layers)
    rows = []
    for w in probe_words:
        d = json.load(open(WORD_DIR / f"{w}.json"))
        keep, X = word_states(model, tok, d["sentences"], d["target_word"], layers, device)
        y = np.array([d["labels"][i] for i in keep])
        for l in layers:
            acc, sd = score(X[l], y)
            rows.append(dict(run=name, model=model_name, word=w, layer=l, n=len(y),
                             n_minority=int(min(np.unique(y, return_counts=True)[1])),
                             accuracy=acc, accuracy_sd=sd, cos_sep=cos_sep(X[l], y),
                             norm=float(np.linalg.norm(X[l], axis=1).mean())))
        print(f"{name} {w}: n={len(y)}  acc(last layer)={rows[-1]['accuracy']:.3f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    tmp.rename(out)   # only complete files get the final name
    print(f"{name}: written {out} ({len(rows)} rows)", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--test", action="store_true", help="2 words of one adapter, written to linear_probe_test/")
    a = ap.parse_args()
    J = jobs()
    print(f"{len(J)} jobs in total", flush=True)
    if a.test:
        name, m, ad = next(j for j in J if j[0].endswith("llama-3-8b_ta_pull_s0"))
        run(name, m, ad, n_words=2, out_dir=OUT.parent / "linear_probe_test")
        return
    for k, (name, m, ad) in enumerate(J):
        if k % a.parts == a.part:
            run(name, m, ad)
    print(f"PART {a.part} DONE", flush=True)


if __name__ == "__main__":
    main()