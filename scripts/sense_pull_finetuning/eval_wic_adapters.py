"""Experiment 2: WiC (Word-in-Context), a benchmark that depends directly on word senses.

Every saved adapter (and the 5 pretrained models) is evaluated on the full WiC validation set
(638 pairs; the test labels are not public). Scoring is the same as for the nine choice-scored
benchmarks of the paper (score_mc of eval_broad.py: mean log-probability per option token,
right padding), with the prompt of the pipeline's existing WiC loader and the options " yes" / " no".

Two prompt settings, written to separate rows; besides accuracy, the AUROC of the margin
log p(yes) - log p(no) is reported, which does not depend on a bias towards one answer:
  zero-shot  : the prompt alone, as for the other benchmarks
  4-shot     : 4 fixed training examples (2 yes, 2 no, seed 0) before the prompt, in case zero-shot
               accuracy is at chance for every model (WiC is hard zero-shot for 7-8B models)

New file only: imports the pipeline code without changing it; writes
    results/analysis/_finetune/wic_eval/<run>.csv   (one row per item and setting)
Existing outputs are skipped, so the script can be restarted.

Run from semantic_thesis_pipeline/, one process per GPU:
    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/eval_wic_adapters.py --part 0 --parts 8
Smoke test (40 items of one adapter, separate folder):
    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/eval_wic_adapters.py --test
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
for _d in ("scripts/semcor", "scripts/sense_pull_finetuning"):   # eval_broad.py lives in one of them
    if (ROOT / _d / "eval_broad.py").exists():
        sys.path.insert(0, str(ROOT / _d))
        break
from src.models.hf_loader import load_model_and_tokenizer   # noqa: E402  (unchanged)
from eval_broad import D                                        # noqa: E402  (unchanged: benchmark data folder)
from sklearn.metrics import roc_auc_score                         # noqa: E402


@torch.no_grad()
def option_scores(model, tok, items, device, bs=16, max_len=512):
    """Mean log-prob per option token, as score_mc in eval_broad.py, but returning the scores
    of every option (score_mc only returns the argmax)."""
    seqs = []
    for i, it in enumerate(items):
        ctx = tok(it["prompt"])["input_ids"]
        for k, o in enumerate(it["options"]):
            seqs.append((i, k, ctx, tok(o, add_special_tokens=False)["input_ids"]))
    seqs.sort(key=lambda x: len(x[2]) + len(x[3]))
    scores, pad = {}, tok.pad_token_id
    for s in range(0, len(seqs), bs):
        chunk = seqs[s:s + bs]
        full = [(c + o)[-max_len:] for _, _, c, o in chunk]
        L = max(len(f) for f in full)
        ids = torch.full((len(full), L), pad, dtype=torch.long)
        att = torch.zeros((len(full), L), dtype=torch.long)
        for r, f in enumerate(full):
            ids[r, :len(f)] = torch.tensor(f); att[r, :len(f)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for r, (i, k, c, o) in enumerate(chunk):
            n = len(full[r]); m = min(len(o), n - 1)
            pos = torch.arange(n - m - 1, n - 1, device=device)
            tgt = ids[r, n - m:n].to(device)
            lp = torch.log_softmax(logits[r, pos].float(), dim=-1)
            scores[(i, k)] = lp[torch.arange(m, device=device), tgt].mean().item()
        del logits
    return [[scores[(i, k)] for k in range(len(it["options"]))] for i, it in enumerate(items)]

ADAPTERS = ROOT / "adapters"
OUT = ROOT / "results/analysis/_finetune/wic_eval"
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
WIC = D / "SuperGLUE/WiC"


def prompt(r):   # identical to load_wic in src/finetune/sep_regularised_finetune.py
    return (f"Sentence 1: {r['sentence1']}\n"
            f"Sentence 2: {r['sentence2']}\n"
            f"Question: Is the word \"{r['word']}\" used with the same "
            f"meaning in both sentences?\nAnswer:")


def is_true(r):
    return str(r["label"]).lower() == "true"


def load():
    """Validation items and the 4-shot prefix. The examples come from a train file if one exists;
    otherwise 4 fixed validation items (2 yes, 2 no, seed 0) are used as examples and left out of
    the evaluation, for both settings, so zero-shot and 4-shot are scored on the same items."""
    val = [json.loads(l) for l in open(WIC / "val.jsonl", encoding="utf-8") if l.strip()]
    train_files = sorted(WIC.glob("train*.jsonl"))
    rng = random.Random(0)
    if train_files:
        pool, source = [json.loads(l) for l in open(train_files[0], encoding="utf-8") if l.strip()], train_files[0].name
        held = set()
    else:
        pool, source = val, "4 validation items (held out)"
    yes = rng.sample([i for i, r in enumerate(pool) if is_true(r)], 2)
    no = rng.sample([i for i, r in enumerate(pool) if not is_true(r)], 2)
    ex = [yes[0], no[0], yes[1], no[1]]
    if not train_files:
        held = set(ex)
    shots = "".join(prompt(pool[i]) + (" yes" if is_true(pool[i]) else " no") + "\n\n" for i in ex)
    items = [dict(item=i, gold=0 if is_true(r) else 1, prompt=prompt(r))
             for i, r in enumerate(val) if i not in held]
    return items, shots, source


def jobs():
    out = [(f"pretrained_{m}", m, None) for m in MODELS]
    for d in sorted(ADAPTERS.iterdir()):
        mm = re.match(r"final_gsm8k_full_(.+?)_(baseline|ta_pull(?:_last\d+)?)_s(\d+)$", d.name)
        if mm and mm.group(1) in MODELS:
            out.append((d.name, mm.group(1), d))
    return out


def run(name, model_name, adapter, limit=0, out_dir=OUT):
    out = out_dir / f"{name}.csv"
    if out.exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    items, shots, _ = load()
    if limit:
        items = items[:limit]
    tok, model = load_model_and_tokenizer(model_name)[:2]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for setting, prefix in [("zero_shot", ""), ("four_shot", shots)]:
        it = [dict(prompt=prefix + x["prompt"], options=[" yes", " no"]) for x in items]
        sc = option_scores(model, tok, it, device)
        for x, (sy, sn) in zip(items, sc):
            p = 0 if sy >= sn else 1
            rows.append(dict(run=name, model=model_name, setting=setting, item=x["item"], gold=x["gold"],
                             score_yes=sy, score_no=sn, margin=sy - sn, pred=p, correct=int(p == x["gold"])))
        r_ = [r for r in rows if r["setting"] == setting]
        acc = np.mean([r["correct"] for r in r_])
        yes = np.mean([r["pred"] == 0 for r in r_])
        g = [1 - r["gold"] for r in r_]   # 1 = same meaning
        auc = roc_auc_score(g, [r["margin"] for r in r_]) if len(set(g)) == 2 else float("nan")
        print(f"{name} {setting}: accuracy {acc:.4f}  share answered yes {yes:.3f}  AUROC of yes-no margin {auc:.4f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.rename(out)
    print(f"{name}: written {out} ({len(rows)} rows)", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    J = jobs()
    items, shots, source = load()
    print(f"{len(J)} jobs; WiC items evaluated: {len(items)}; "
          f"labels yes/no: {sum(x['gold'] == 0 for x in items)}/{sum(x['gold'] == 1 for x in items)}; "
          f"4-shot examples from: {source}", flush=True)
    if a.test:
        name, m, ad = next(j for j in J if j[0].endswith("llama-3-8b_ta_pull_s0"))
        run(name, m, ad, limit=120, out_dir=OUT.parent / "wic_eval_test")
        return
    for k, (name, m, ad) in enumerate(J):
        if k % a.parts == a.part:
            run(name, m, ad)
    print(f"PART {a.part} DONE", flush=True)


if __name__ == "__main__":
    main()