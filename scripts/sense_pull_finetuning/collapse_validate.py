"""Validation run for the collapse and centring check (evaluation only, no training).

Same 50 held-out words and sentences as the paper's probe (FixedSenseProbe, seed 12345, first subword), last 10
layers and the middle layer. Adds, relative to collapse_check.py:
  1. truncation guard: a target at or beyond the model's input length is rejected (and counted), never replaced
  2. permutation tests: 1,000 within-word label permutations, the same permutations in every layer, so that
     layer averages can be tested; the permutation means are stored
  3. (seed variability: computed in the summary from the per-run files)
  4. float32: --dtype float32 runs a genuine float32 forward pass (model loaded in float32 over the visible GPUs)
  5. out-of-sample centring
       global:     shared direction (target mean; non-target mean and principal directions) estimated from
                   sentences of 50 OTHER words (disjoint from the probe words)
       word-level: split-half cross-fitting (word mean from one half, residuals of the other half), compared
                   with the in-sample value on the same halves; plus spare sentences of the same word where
                   at least 2 are available in both senses
  6. shared-reference centring: --ref-estimates applies the reference run's estimated directions
  7. example hashes (word, sentence, target index, label)
  8. per-word factorisation Sep = rho^2 Sep_c and the assumption checks
       A1: a_i = |m^T e_i| / (||m|| ||e_i||)       A2: CV of ||h_i|| within each word

    python scripts/sense_pull_finetuning/collapse_validate.py --model llama-3-8b --adapter adapters/<name> \
        [--ref-estimates results/analysis/_finetune/collapse_validate/<reference>.npz] [--dtype float32]
"""
import argparse
import hashlib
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
N_PERM = 1000
N_OTHER_WORDS = 50
PERM_METHODS = ["word", "other_pc3", "other_pc3_oos"]
OUT_DIR = ROOT / "results/analysis/_finetune/collapse_validate"
WORD_DIR = ROOT / "data/raw/semcor_words"


# ---------------------------------------------------------------- separation measures

def word_blocks(word_id):
    return [(w, (word_id == w).nonzero()[0]) for w in np.unique(word_id)]


def per_word_sep(X, blocks, sense):
    """Sep of Eq. (1) per word: same-sense minus different-sense mean cosine (self-pairs excluded)."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)
    out = []
    for _, idx in blocks:
        D = Xn[idx] @ Xn[idx].T
        s = sense[idx]
        ss = (s[:, None] == s[None, :]) & ~np.eye(len(idx), dtype=bool)
        dd = s[:, None] != s[None, :]
        out.append(D[ss].mean() - D[dd].mean() if ss.any() and dd.any() else np.nan)
    return np.array(out)


def perm_means(X, blocks, perms):
    """Mean over words of Sep for every permutation (perms: list per word of [P, n_w] label arrays)."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)
    total, count = 0.0, 0
    for (_, idx), L in zip(blocks, perms):
        D = Xn[idx] @ Xn[idx].T
        same = L[:, :, None] == L[:, None, :]                       # [P, n, n]
        eye = np.eye(len(idx), dtype=bool)
        ss = same & ~eye
        dd = ~same
        n_ss, n_dd = ss[0].sum(), dd[0].sum()                       # group sizes are kept, counts are constant
        if n_ss == 0 or n_dd == 0:
            continue
        sep = (ss * D).sum((1, 2)) / n_ss - (dd * D).sum((1, 2)) / n_dd
        total = total + sep
        count += 1
    return total / count


def pcs(O, k=5):
    om = O.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(O - om, full_matrices=False)
    return om, Vt[:k]


def project_out(X, om, V, k):
    Y = X - om
    return Y - (Y @ V[:k].T) @ V[:k]


# ---------------------------------------------------------------- data

def build_other_words(probe_words, rng):
    manifest = json.load(open(WORD_DIR / "_manifest.json"))["words"]
    names = [w["word"] for w in manifest if w["word"] not in set(probe_words) and w["word"] != "example"]
    rng.shuffle(names)
    return names[:N_OTHER_WORDS]


def examples_for(tok, words, per_sense, rng, exclude=None):
    """Sentences of the given words, at most per_sense per sense, with the first-subword target index."""
    from src.extraction.target_token_extractor import find_target_token_index
    out = []
    for w in words:
        d = json.load(open(WORD_DIR / f"{w}.json"))
        by = {}
        for s, lab in zip(d["sentences"], d["labels"]):
            if exclude and (w, s) in exclude:
                continue
            t, ok = find_target_token_index(tok, s, d["target_word"])
            if t is not None and ok:
                by.setdefault(lab, []).append((s, t, lab))
        for lab, v in by.items():
            for s, t, l in rng.sample(v, min(per_sense, len(v))):
                out.append({"word": w, "sentence": s, "token": t, "label": l})
    return out


# ---------------------------------------------------------------- forward pass

@torch.no_grad()
def collect(model, tok, items, layers, device, max_length, n_prefix, rng, other=True):
    """Target vectors (and sampled non-target vectors) per layer; rejects truncated targets."""
    T = {l: [] for l in layers}
    O = {l: [] for l in layers}
    kept, osent, rejected = [], [], 0
    collect.hidden_dtype = None
    by_word = {}
    for x in items:
        by_word.setdefault(x["word"], []).append(x)
    for w, b in by_word.items():
        enc = tok([x["sentence"] for x in b], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        hs = model(**enc, output_hidden_states=True, return_dict=True).hidden_states
        collect.hidden_dtype = str(hs[-1].dtype)                     # dtype actually produced by the forward pass
        lengths = enc["attention_mask"].sum(1).tolist()
        for i, x in enumerate(b):
            if x["token"] >= int(lengths[i]):                       # truncation guard (item 1)
                rejected += 1
                continue
            others = []
            if other:
                cand = [p for p in range(n_prefix, int(lengths[i])) if p != x["token"]]
                others = rng.sample(cand, min(OTHER_PER_SENTENCE, len(cand)))
            for l in layers:
                h = hs[l][i].float().cpu().numpy()
                T[l].append(h[x["token"]])
                for p in others:
                    O[l].append(h[p])
            osent += [len(kept)] * len(others)
            kept.append(x)
    T = {l: np.stack(v).astype(np.float64) for l, v in T.items()}
    O = {l: np.stack(v).astype(np.float64) for l, v in O.items()} if other else None
    return kept, T, O, np.array(osent), rejected


# ---------------------------------------------------------------- per layer

def factorisation(T, blocks, sense):
    """Per word: raw Sep, centred Sep, rho^2 (energy ratio), predicted Sep, A1 and A2 statistics."""
    raw = per_word_sep(T, blocks, sense)
    res = {"rho2": [], "sep_c": [], "a1_mean": [], "a1_max": [], "cv_len": [], "mean_norm": [], "resid_norm": []}
    E = np.zeros_like(T)
    for _, idx in blocks:
        m = T[idx].mean(0)
        e = T[idx] - m
        E[idx] = e
        hn = np.linalg.norm(T[idx], axis=1)
        en = np.linalg.norm(e, axis=1)
        a = np.abs(e @ m) / (np.linalg.norm(m) * en).clip(1e-12)
        res["rho2"].append(float((en ** 2).mean() / (hn ** 2).mean()))
        res["a1_mean"].append(float(a.mean()))
        res["a1_max"].append(float(a.max()))
        res["cv_len"].append(float(hn.std() / hn.mean()))
        res["mean_norm"].append(float(np.linalg.norm(m)))
        res["resid_norm"].append(float(en.mean()))
    res["sep_c"] = per_word_sep(E, blocks, sense).tolist()
    res["sep_raw"] = raw.tolist()
    res["sep_pred"] = (np.array(res["rho2"]) * np.array(res["sep_c"])).tolist()
    return res


def split_halves(blocks, sense, rng):
    """Stratified split of each word's sentences into halves A and B (indices into the target array)."""
    A, B = [], []
    for _, idx in blocks:
        a, b = [], []
        for s in np.unique(sense[idx]):
            j = [int(i) for i in idx[sense[idx] == s]]
            rng.shuffle(j)
            h = len(j) // 2
            a += j[:h]
            b += j[h:]
        A.append(np.array(a))
        B.append(np.array(b))
    return A, B


def xfit(T, blocks, sense, A, B):
    """Word-level cross-fitting: Sep_c of one half with the mean of the other half, vs. its own mean."""
    out_x, out_in = [], []
    for (_, idx), a, b in zip(blocks, A, B):
        vals_x, vals_in = [], []
        for est, ev in ((a, b), (b, a)):
            if len(ev) < 2 or len(est) == 0:
                continue
            s = sense[ev]
            if min(np.bincount(s, minlength=2)) < 2:                 # need same-sense pairs in the evaluated half
                continue
            bl = [(0, np.arange(len(ev)))]
            vals_x.append(per_word_sep(T[ev] - T[est].mean(0), bl, s)[0])
            vals_in.append(per_word_sep(T[ev] - T[ev].mean(0), bl, s)[0])
        out_x.append(float(np.mean(vals_x)) if vals_x else np.nan)
        out_in.append(float(np.mean(vals_in)) if vals_in else np.nan)
    return out_x, out_in


def layer_stats(T, O, osent, blocks, sense, perms, glob_est, ref_est, halves, spare):
    n = T.shape[0]
    word_of = np.zeros(n, dtype=int)
    for k, (_, idx) in enumerate(blocks):
        word_of[idx] = k
    same_w = word_of[:, None] == word_of[None, :]
    same_s = same_w & (sense[:, None] == sense[None, :])
    eye = np.eye(n, dtype=bool)
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True)
    C = Tn @ Tn.T
    On = O / np.linalg.norm(O, axis=1, keepdims=True)
    CO = On @ On.T
    full_len = float(np.linalg.norm(T, axis=1).mean())
    res = {
        "same_word": float(C[same_w & ~eye].mean()), "same_sense": float(C[same_s & ~eye].mean()),
        "diff_sense": float(C[same_w & ~same_s].mean()), "cross_word": float(C[~same_w].mean()),
        "other_tok": float(CO[osent[:, None] != osent[None, :]].mean()), "norm": full_len,
    }
    om, V = pcs(O)
    wm = np.zeros_like(T)
    for _, idx in blocks:
        wm[idx] = T[idx].mean(0)
    X = {"raw": T, "global": T - T.mean(0, keepdims=True), "word": T - wm, "other_mean": T - om,
         "other_pc1": project_out(T, om, V, 1), "other_pc3": project_out(T, om, V, 3),
         "other_pc5": project_out(T, om, V, 5),
         # global out-of-sample: directions estimated from other words' sentences
         "global_oos": T - glob_est["tmean"], "other_mean_oos": T - glob_est["omean"],
         "other_pc3_oos": project_out(T, glob_est["omean"], glob_est["V"], 3)}
    if ref_est is not None:                                          # shared-reference centring (item 6)
        X["ref_global"] = T - ref_est["tmean"]
        X["ref_other_mean"] = T - ref_est["omean"]
        X["ref_other_pc3"] = project_out(T, ref_est["omean"], ref_est["V"], 3)
    res["sep"], res["per_word"], res["residual_ratio"] = {}, {}, {}
    for k, Y in X.items():
        pw = per_word_sep(Y, blocks, sense)
        res["sep"][k] = float(np.nanmean(pw))
        res["per_word"][k] = [round(float(v), 7) for v in pw]
        res["residual_ratio"][k] = float(np.linalg.norm(Y, axis=1).mean()) / full_len
    res["perm_means"] = {k: [round(float(v), 7) for v in perm_means(X[k], blocks, perms)] for k in PERM_METHODS}
    res["factorisation"] = factorisation(T, blocks, sense)
    xf, xin = xfit(T, blocks, sense, *halves)
    res["word_xfit"] = {"oos": xf, "in_sample_same_halves": xin}
    if spare:                                                        # spare sentences of the same word
        sp_oos, sp_in = [], []
        for k, (_, idx) in enumerate(blocks):
            if k in spare:
                sp_oos.append(per_word_sep(T[idx] - spare[k], [(0, np.arange(len(idx)))], sense[idx])[0])
                sp_in.append(res["per_word"]["word"][k])
        res["word_spare"] = {"words": sorted(spare), "oos": [float(v) for v in sp_oos], "in_sample": sp_in}
    return res, {"tmean": T.mean(0, keepdims=True), "omean": om, "V": V}


# ---------------------------------------------------------------- main

def adapter_info(path):
    if path == "none":
        return {}
    cfg = json.load(open(Path(path) / "adapter_config.json"))
    keep = ("base_model_name_or_path", "peft_type", "r", "lora_alpha", "lora_dropout",
            "target_modules", "use_dora", "layers_to_transform")
    return {k: cfg.get(k) for k in keep}


def load(model_name, dtype):
    from src.models.hf_loader import MODEL_PATHS, load_model_and_tokenizer
    if dtype == "float16":
        tok, model = load_model_and_tokenizer(model_name)[:2]
    else:                                                            # genuine float32 forward pass (item 4)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_PATHS[model_name], trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATHS[model_name], dtype=torch.float32,
                                                     device_map="auto", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, model, MODEL_PATHS[model_name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(N_LAYERS))
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--ref-estimates", default=None, help="npz of the reference run (shared-reference centring)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--n-perm", type=int, default=N_PERM, help="number of within-word permutations")
    a = ap.parse_args()

    from peft import PeftModel
    from src.finetune.sense_probe import FixedSenseProbe

    base = f"pretrained_{a.model}" if a.adapter == "none" else Path(a.adapter).name
    name = base + ("_fp32" if a.dtype == "float32" else "")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = adapter_info(a.adapter)
    tok, model, model_path = load(a.model, a.dtype)
    base_ok = (None if not info else
               Path(str(info["base_model_name_or_path"])).resolve() == Path(model_path).resolve())
    if base_ok is False:
        print(f"WARNING: adapter base model {info['base_model_name_or_path']} differs from {model_path}", flush=True)
    if a.adapter != "none":
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    device = next(model.parameters()).device
    dtypes = {"base_weights": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" not in n}),
              "adapter_weights": sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n})}

    L = N_LAYERS[a.model]
    layers = sorted(set(range(L - 9, L + 1)) | {L // 2})
    probe = FixedSenseProbe(tok, device)
    n_prefix = len(tok("Example sentence:")["input_ids"]) + 1
    items = [dict(x, word=w) for w, b in zip(probe.words, probe.batches) for x in b]
    kept, T, O, osent, rejected = collect(model, tok, items, layers, device, probe.max_length, n_prefix,
                                          random.Random(0))
    dtypes["hidden_states"] = collect.hidden_dtype
    print(f"dtypes: {dtypes}", flush=True)
    word_id = np.array([probe.words.index(x["word"]) for x in kept])
    sense_names = {w: sorted({x["label"] for x in kept if x["word"] == w}) for w in probe.words}
    sense = np.array([sense_names[x["word"]].index(x["label"]) for x in kept])
    blocks = word_blocks(word_id)

    # global out-of-sample estimates: 50 other words, at most 8 sentences per sense (item 5)
    other_words = build_other_words(probe.words, random.Random(1))
    oth = examples_for(tok, other_words, 8, random.Random(2))
    _, To, Oo, _, rej_o = collect(model, tok, oth, layers, device, probe.max_length, n_prefix, random.Random(3))
    glob_est = {l: {"tmean": To[l].mean(0, keepdims=True), **dict(zip(("omean", "V"), pcs(Oo[l])))}
                for l in layers}

    # word-level spare sentences (same word, not used by the probe), where >= 2 exist in both senses
    used = {(x["word"], x["sentence"]) for x in kept}
    spare_items = examples_for(tok, probe.words, 10 ** 6, random.Random(4), exclude=used)
    sp_by = {}
    for x in spare_items:
        sp_by.setdefault(x["word"], []).append(x)
    spare_ok = [w for w, v in sp_by.items()
                if len({x["label"] for x in v}) == 2
                and min(sum(x["label"] == s for x in v) for s in {x["label"] for x in v}) >= 2]
    spare_vecs = {}
    if spare_ok:
        sp_items = []
        for w in spare_ok:                                           # balanced: same number per sense
            v = sp_by[w]
            labs = sorted({x["label"] for x in v})
            k = min(sum(x["label"] == s for x in v) for s in labs)
            for s in labs:
                sp_items += [x for x in v if x["label"] == s][:k]
        sp_kept, Ts, _, _, _ = collect(model, tok, sp_items, layers, device, probe.max_length, n_prefix,
                                       random.Random(5), other=False)
        for l in layers:
            spare_vecs[l] = {probe.words.index(w): Ts[l][[i for i, x in enumerate(sp_kept) if x["word"] == w]].mean(0)
                             for w in spare_ok}

    ref_est = None
    if a.ref_estimates:
        z = np.load(a.ref_estimates)
        ref_est = {l: {"tmean": z[f"tmean_{l}"], "omean": z[f"omean_{l}"], "V": z[f"V_{l}"]} for l in layers}

    prng = np.random.default_rng(0)                                  # the same permutations in every layer (item 2)
    perms = [np.stack([prng.permutation(sense[idx]) for _ in range(a.n_perm)]) for _, idx in blocks]
    halves = split_halves(blocks, sense, random.Random(6))

    hashes = [hashlib.sha1(f"{x['word']}|{x['sentence']}|{x['token']}|{x['label']}".encode()).hexdigest()[:16]
              for x in kept]                                         # item 7
    res = {"name": name, "model": a.model, "adapter": a.adapter, "dtype": a.dtype, "adapter_config": info,
           "base_model_matches": base_ok, "dtypes": dtypes, "ref_estimates": a.ref_estimates, "words": probe.words,
           "n_targets": len(kept), "n_rejected_truncated": rejected, "n_other": int(len(osent)),
           "other_words": other_words, "n_other_word_sentences": len(To[layers[0]]),
           "n_rejected_other_words": rej_o, "spare_words": spare_ok, "n_perm": a.n_perm,
           "example_hashes": hashes,
           "hash_all": hashlib.sha1("".join(hashes).encode()).hexdigest(),
           "middle_layer": L // 2, "layers": {}}
    est_save = {}
    for l in layers:
        res["layers"][str(l)], est = layer_stats(T[l], O[l], osent, blocks, sense, perms, glob_est[l],
                                                 ref_est[l] if ref_est else None, halves,
                                                 spare_vecs.get(l, {}))
        for k, v in est.items():
            est_save[f"{k}_{l}"] = v
    json.dump(res, open(out_dir / f"{name}.json", "w"))
    np.savez(out_dir / f"{name}.npz", **est_save)
    last = res["layers"][str(L)]
    print(f"{name}: kept {len(kept)} rejected {rejected} | last layer sep raw {last['sep']['raw']:.2e} "
          f"word {last['sep']['word']:.4f} other_pc3_oos {last['sep']['other_pc3_oos']:.4f} | "
          f"hash {res['hash_all'][:12]} -> {out_dir / (name + '.json')}", flush=True)


if __name__ == "__main__":
    main()
