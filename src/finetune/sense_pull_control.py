"""Sense-label-agnostic control for the pull loss.

Runs src.finetune.sense_pull_regulariser.main() UNCHANGED, except that inside each word the sense
labels of the SemCor sentences are randomly permuted before the batches are built. The permutation
keeps the number of sentences per sense, so make_batches() produces exactly the same batch structure
(same words, same batch sizes, same number of steps) as the real pull run of the same seed; only which
sentences are called "anchor sense" and "other sense" becomes random.
Question tested: does the effect of the pull loss need sense-conditioned pairing, or is pulling
occurrences of the same word together enough?

Also saves, per step, the gradient norm before clipping (logs/<tag>_s<seed>_gradnorm.json), and prints
how many anchor-other pairs really are different senses after the permutation.

    python -m src.finetune.sense_pull_control --model qwen2.5-7b --task gsm8k_full --seed 0 \
        --layers 25-28 --loss ta_pull --span mean --tag qwen2.5-7b_ta_pull_shuf \
        --save-adapter adapters/final_gsm8k_full_qwen2.5-7b_ta_pull_shuf_s0
"""
import json
import random
import sys
from pathlib import Path

import torch

import src.finetune.sense_pull_regulariser as reg


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SEED = int(_arg("--seed", 0))
TAG = _arg("--tag", "control")
STATS = {}

_orig_load = reg.load_semantic_data
_orig_batches = reg.make_batches
_orig_clip = torch.nn.utils.clip_grad_norm_
GRAD_NORMS = []


def shuffled_semantic_data(tokenizer, exclude=(), strip_prefix=False):
    data = _orig_load(tokenizer, exclude=exclude, strip_prefix=strip_prefix)
    rng = random.Random(f"sense-control-{SEED}")   # own generator: global random/torch state untouched
    changed = total = 0
    out = {}
    for word in sorted(data):
        senses = sorted(data[word])
        items = [dict(x, true_sense=s) for s in senses for x in data[word][s]]
        counts = [len(data[word][s]) for s in senses]
        perm = rng.sample(items, len(items))   # random permutation within the word
        new, i = {}, 0
        for s, c in zip(senses, counts):        # same number of sentences per sense as before
            new[s] = perm[i:i + c]
            i += c
        changed += sum(x["true_sense"] != s for s in senses for x in new[s])
        total += len(items)
        out[word] = new
    STATS["sentences"] = total
    STATS["label_changed_frac"] = changed / total
    print(f"[control] sense labels permuted within each word: {100 * changed / total:.1f}% of "
          f"{total} sentences changed label", flush=True)
    return out


def batches_with_stats(data, B=16, seed=0):
    batches = _orig_batches(data, B=B, seed=seed)
    diff = pairs = 0
    for b in batches:
        a = b[0]["true_sense"]
        diff += sum(x["true_sense"] != a for x in b[1:])
        pairs += len(b) - 1
    STATS["batches"] = len(batches)
    STATS["batch_sizes"] = [len(b) for b in batches]
    STATS["true_different_sense_pair_frac"] = diff / pairs
    print(f"[control] {len(batches)} batches; anchor-other pairs that are truly different senses: "
          f"{100 * diff / pairs:.1f}% (real pull run: 100%)", flush=True)
    return batches


def clip_and_record(params, max_norm, *args, **kwargs):
    norm = _orig_clip(params, max_norm, *args, **kwargs)
    GRAD_NORMS.append(float(norm))
    return norm


reg.load_semantic_data = shuffled_semantic_data
reg.make_batches = batches_with_stats
torch.nn.utils.clip_grad_norm_ = clip_and_record

if __name__ == "__main__":
    reg.main()
    out = Path("logs") / f"{TAG}_s{SEED}_gradnorm.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"tag": TAG, "seed": SEED, "grad_norm_before_clip": GRAD_NORMS, **STATS}, open(out, "w"))
    print(f"[control] gradient norms ({len(GRAD_NORMS)} steps) -> {out}", flush=True)
