"""Collapse and centring check on a saved adapter (evaluation only, no training).

Uses the same 50 held-out words and sentences as the probe of the paper (FixedSenseProbe,
seed 12345, first subword of the target), on the last 10 layers and the middle layer.

Per layer it records
  alignment   same_word, same_sense, diff_sense (cosines within a word), cross_word (between words),
              other_tok (between non-target tokens of different sentences), norm, pc1 (share of
              variance of the target vectors on their first principal component)
  separation  Sep of Eq. (1) after each centring method, the mean over words, and a permutation null
              (sense labels shuffled within each word, 20 times)
  residuals   length of the target vectors after centring, relative to their full length

Centring methods (how the shared component is estimated before Sep is computed):
  raw         no centring (the measure of the paper)
  global      subtract the mean of all target vectors of the layer (all words, both senses)
  word        subtract the mean of the word's own vectors (both senses)
  other_mean  subtract the mean of the non-target tokens (estimated without any sense label)
  other_pcK   other_mean, then also remove the top K principal directions of the non-target tokens (K = 1, 3, 5)

Per-word values are stored as well, so every result can be recomputed at word level.

    python scripts/sense_pull_finetuning/collapse_check.py --model llama-3-8b --adapter adapters/<name>
    python scripts/sense_pull_finetuning/collapse_check.py --model llama-3-8b --adapter none
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

N_LAYERS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
OTHER_PER_SENTENCE = 4
N_PERM = 20
OUT_DIR = ROOT / "results/analysis/_finetune/collapse_check"


def per_word_sep(X, word_id, sense_id):
    """Sep of Eq. (1) for every word (same-sense minus different-sense mean cosine)."""
    Xn = F.normalize(X, dim=-1)
    out = []
    for w in word_id.unique().tolist():
        idx = (word_id == w).nonzero().flatten()
        D = Xn[idx] @ Xn[idx].T
        s = sense_id[idx]
        ss = (s[:, None] == s[None, :]) & ~torch.eye(len(idx), dtype=torch.bool)
        dd = s[:, None] != s[None, :]
        out.append(float(D[ss].mean() - D[dd].mean()) if ss.any() and dd.any() else float("nan"))
    return np.array(out)


def shuffled(sense_id, word_id, gen):
    s = sense_id.clone()
    for w in word_id.unique().tolist():
        idx = (word_id == w).nonzero().flatten()
        s[idx] = s[idx][torch.randperm(len(idx), generator=gen)]
    return s


def centrings(T, word_id, O):
    out = {"raw": T, "global": T - T.mean(0, keepdim=True)}
    # (A leave-one-out word mean gives T_i - mean scaled by n/(n-1), the same cosines: not a separate test.)
    wm = torch.zeros_like(T)
    for w in word_id.unique().tolist():
        m = word_id == w
        wm[m] = T[m].mean(0, keepdim=True)
    out["word"] = T - wm
    om = O.mean(0, keepdim=True)
    out["other_mean"] = T - om
    _, _, V = torch.linalg.svd(O - om, full_matrices=False)
    for k in (1, 3, 5):
        P = V[:k].T @ V[:k]
        out[f"other_pc{k}"] = (T - om) - (T - om) @ P
    return out


def layer_stats(T, word_id, sense_id, O, osent):
    n = T.shape[0]
    eye = torch.eye(n, dtype=torch.bool)
    same_w = word_id[:, None] == word_id[None, :]
    same_s = same_w & (sense_id[:, None] == sense_id[None, :])
    Tn = F.normalize(T, dim=-1)
    C = Tn @ Tn.T
    On = F.normalize(O, dim=-1)
    CO = On @ On.T
    var = torch.linalg.svdvals(T - T.mean(0, keepdim=True)) ** 2
    full_len = float(T.norm(dim=-1).mean())

    res = {
        "same_word": float(C[same_w & ~eye].mean()),
        "same_sense": float(C[same_s & ~eye].mean()),
        "diff_sense": float(C[same_w & ~same_s].mean()),
        "cross_word": float(C[~same_w].mean()),
        "other_tok": float(CO[osent[:, None] != osent[None, :]].mean()),
        "norm": full_len,
        "pc1": float(var[0] / var.sum()),
        "sep": {}, "sep_null_mean": {}, "sep_null_sd": {}, "residual_ratio": {}, "per_word": {},
    }
    gen = torch.Generator().manual_seed(0)
    perms = [shuffled(sense_id, word_id, gen) for _ in range(N_PERM)]
    for name, X in centrings(T, word_id, O).items():
        pw = per_word_sep(X, word_id, sense_id)
        null = [float(np.nanmean(per_word_sep(X, word_id, p))) for p in perms]
        res["sep"][name] = float(np.nanmean(pw))
        res["sep_null_mean"][name] = float(np.mean(null))
        res["sep_null_sd"][name] = float(np.std(null))
        res["residual_ratio"][name] = float(X.norm(dim=-1).mean()) / full_len
        res["per_word"][name] = [round(float(v), 6) for v in pw]
    return res


def adapter_info(path):
    """Configuration of the adapter as saved by PEFT, recorded so that runs can be checked."""
    if path == "none":
        return {}
    cfg = json.load(open(Path(path) / "adapter_config.json"))
    keep = ("base_model_name_or_path", "peft_type", "r", "lora_alpha", "lora_dropout",
            "target_modules", "use_dora", "layers_to_transform")
    return {k: cfg.get(k) for k in keep}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(N_LAYERS))
    ap.add_argument("--adapter", default="none")
    a = ap.parse_args()

    from peft import PeftModel
    from src.models.hf_loader import MODEL_PATHS, load_model_and_tokenizer
    from src.finetune.sense_probe import FixedSenseProbe

    name = f"pretrained_{a.model}" if a.adapter == "none" else Path(a.adapter).name
    out = OUT_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    info = adapter_info(a.adapter)
    base = info.get("base_model_name_or_path")
    base_ok = None if base is None else Path(str(base)).resolve() == Path(MODEL_PATHS[a.model]).resolve()
    if base_ok is False:
        print(f"WARNING: adapter base model {base} differs from {MODEL_PATHS[a.model]}", flush=True)

    tok, model = load_model_and_tokenizer(a.model)[:2]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"          # target indices count from the start of the sentence
    if a.adapter != "none":
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    device = next(model.parameters()).device

    L = N_LAYERS[a.model]
    layers = sorted(set(range(L - 9, L + 1)) | {L // 2})   # last 10 layers + middle layer
    probe = FixedSenseProbe(tok, device)                    # same words and sentences as the paper
    rng = random.Random(0)
    # The prefix "Example sentence:" is identical in every sentence, so a decoder gives its tokens
    # identical hidden states; non-target tokens are therefore taken only after the prefix.
    n_prefix = len(tok("Example sentence:")["input_ids"]) + 1

    T = {l: [] for l in layers}
    O = {l: [] for l in layers}
    word_id, sense_id, osent = [], [], []
    sent_no = 0
    for wi, b in enumerate(probe.batches):
        enc = tok([x["sentence"] for x in b], padding=True, truncation=True,
                  max_length=probe.max_length, return_tensors="pt").to(device)
        hs = model(**enc, output_hidden_states=True, return_dict=True).hidden_states
        senses = sorted({x["label"] for x in b})
        lengths = enc["attention_mask"].sum(1).tolist()
        picks = []
        for i, x in enumerate(b):
            t = min(x["token"], hs[0].shape[1] - 1)
            cand = [p for p in range(n_prefix, int(lengths[i])) if p != t]
            picks.append((t, rng.sample(cand, min(OTHER_PER_SENTENCE, len(cand)))))
            word_id.append(wi)
            sense_id.append(senses.index(x["label"]))
            osent += [sent_no] * len(picks[-1][1])
            sent_no += 1
        for l in layers:
            h = hs[l].float()
            for i, (t, others) in enumerate(picks):
                T[l].append(h[i, t].cpu())
                for p in others:
                    O[l].append(h[i, p].cpu())

    word_id, sense_id, osent = map(torch.tensor, (word_id, sense_id, osent))
    res = {"name": name, "model": a.model, "adapter": a.adapter, "adapter_config": info,
           "base_model_matches": base_ok, "words": probe.words, "n_targets": len(word_id),
           "n_other": len(osent), "middle_layer": L // 2, "layers": {}}
    for l in layers:
        res["layers"][str(l)] = layer_stats(torch.stack(T[l]), word_id, sense_id,
                                            torch.stack(O[l]), osent)
    json.dump(res, open(out, "w"))
    last = res["layers"][str(L)]
    print(f"{name}: last layer same_word {last['same_word']:.4f} cross_word {last['cross_word']:.4f} "
          f"other_tok {last['other_tok']:.4f} sep raw {last['sep']['raw']:.5f} "
          f"word {last['sep']['word']:.4f} (null {last['sep_null_mean']['word']:.4f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
