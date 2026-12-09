"""Probe validation, stage 2 (CPU only): scores the saved probe features and runs the statistics.

Scoring uses the 28 Oct classifier unchanged (linear_probe_adapters.score: StandardScaler + logistic regression
inside a pipeline, StratifiedKFold with k = min(5, minority), shuffle, random_state 0).

  1. reproduction: observed accuracies vs the 28 Oct CSVs (linear_probe/<run>.csv), per run (expected identical)
  2. label-permutation null: for every word, N_PERM within-word permutations of the sense labels (the same
     permutations in every run); folds are drawn from the PERMUTED labels inside score(); preprocessing stays
     inside each training fold (pipeline). Null layers: the last layer, the last-4 and last-10 boundaries and the
     middle layer.
  3. primary analysis: paired pull - reference accuracy per word (seeds averaged first, then the layers of the
     setting), mean over the 50 words with a 95% bootstrap CI and a sign-flip test over words (10,000 flips);
     number of words with a decrease
  4. per-seed paired differences (mean over words)
  5. accuracy above the empirical null, per condition, with a bootstrap CI over words
  6. model-level association (5 models, settings averaged): probe drop vs other_pc3 drop from the collapse
     validation run; Spearman and leave-one-model-out
Per-word results are written to CSV so that the words that lose recoverability can be identified.

    OMP_NUM_THREADS=1 python scripts/sense_pull_finetuning/probe_validate_stats.py --jobs 60
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

FEAT = ROOT / "results/analysis/_finetune/probe_features"
OLD = ROOT / "results/analysis/_finetune/linear_probe"
VAL = ROOT / "results/analysis/_finetune/collapse_validate"
OUT = ROOT / "results/analysis/_finetune/probe_validate"
N_LAYERS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
SETTINGS = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}
N_PERM = 20


def null_layers(L):
    return sorted({L, L - 3, L - 9, L // 2})


def score_word(path, k, n_perm):
    """Observed accuracy for every layer; permutation-null accuracies for the null layers."""
    import linear_probe_adapters as lp
    z = np.load(path)
    y = z[f"y_{k}"]
    layers = [int(l) for l in z["layers"]]
    L = max(layers)
    rng = np.random.default_rng(1000 + k)                   # same permutations for this word in every run
    perms = [rng.permutation(y) for _ in range(n_perm)]
    out = []
    for l in layers:
        X = z[f"X_{k}_{l}"].astype(np.float32)
        acc, _ = lp.score(X, y)
        nulls = [lp.score(X, yp)[0] for yp in perms] if l in null_layers(L) else []
        out.append({"word_index": k, "layer": l, "n": len(y), "accuracy": acc,
                    "null_mean": float(np.nanmean(nulls)) if nulls else "",
                    "null_sd": float(np.nanstd(nulls)) if nulls else ""})
    return out


def score_run(path, jobs, n_perm):
    from joblib import Parallel, delayed
    z = np.load(path)
    words = [str(w) for w in z["words"]]
    res = Parallel(n_jobs=jobs)(delayed(score_word)(path, k, n_perm) for k in range(len(words)))
    rows = []
    for k, r in enumerate(res):
        for x in r:
            x["word"] = words[k]
            rows.append(x)
    return rows, str(z["hash_all"])


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def signflip(d, n=10000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], (n, len(d)))
    null = (s * np.abs(d)).mean(1)
    return float((1 + np.sum(np.abs(null) >= abs(d.mean()))) / (1 + n))   # two-sided


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.stem for p in FEAT.glob("*.npz") if not p.stem.endswith(".tmp"))
    print(f"{len(runs)} runs with features", flush=True)

    # score every run (cached per run)
    acc, hashes = {}, {}
    for n in runs:
        cache = OUT / f"{n}.csv"
        if cache.exists():
            rows = list(csv.DictReader(open(cache)))
            hashes[n] = rows[0].get("hash", "")
        else:
            rows, h = score_run(FEAT / f"{n}.npz", a.jobs, a.n_perm)
            for r in rows:
                r["hash"] = h
            with open(cache, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            hashes[n] = h
            print(f"  scored {n}", flush=True)
        acc[n] = {(r["word"], int(r["layer"])): r for r in rows}

    rep = []

    def say(s=""):
        print(s)
        rep.append(s)

    model_of = {n: next(m for m in N_LAYERS if f"_{m}_" in n or n.endswith(f"_{m}")) for n in runs}
    say(f"sentence-set hashes: {len(set(hashes.values()))} distinct (one per tokenizer family expected)")

    # 1. reproduction of the 28 Oct accuracies
    say("\n[1] reproduction of the 28 Oct probe accuracies (max |difference| per run)")
    worst = 0.0
    for n in runs:
        p = OLD / f"{n}.csv"
        if not p.exists():
            continue
        old = {(r["word"], int(r["layer"])): float(r["accuracy"]) for r in csv.DictReader(open(p))}
        diffs = [abs(float(acc[n][k]["accuracy"]) - v) for k, v in old.items()
                 if k in acc[n] and not np.isnan(v)]
        worst = max(worst, max(diffs) if diffs else 0.0)
    say(f"    largest difference over all runs with a 28 Oct file: {worst:.2e}")

    def word_layer_mean(n, layers, key="accuracy"):
        words = sorted({w for (w, _) in acc[n]})
        return words, np.array([np.nanmean([float(acc[n][(w, l)][key]) for l in layers
                                            if acc[n][(w, l)][key] != ""]) for w in words])

    # 2. empirical chance level
    say("\n[2] label-permutation null (mean null accuracy over words and null layers), per condition")
    for cond in ["pretrained", "baseline", "ta_pull", "dora_baseline", "dora_ta_pull"]:
        vals = []
        for n in runs:
            kind = "pretrained" if n.startswith("pretrained") else n.split(f"{model_of[n]}_")[1].rsplit("_s", 1)[0]
            if kind.startswith("ta_pull_last"):
                kind = "ta_pull"
            if kind != cond:
                continue
            vals += [float(r["null_mean"]) for r in acc[n].values() if r["null_mean"] != ""]
        if vals:
            say(f"    {cond:14s} null accuracy mean {np.nanmean(vals):.3f}  (5-95%: {np.nanpercentile(vals, 5):.3f}-"
                f"{np.nanpercentile(vals, 95):.3f}, {len(vals)} word-layers)")

    # 3-5. paired analysis per setting
    say("\n[3] paired pull - reference probe accuracy per word (seeds 0-2 averaged, then setting layers); "
        "bootstrap CI and sign-flip test over the 50 words")
    say("[4] per-seed paired differences (mean over words)")
    say("[5] accuracy above the empirical null (null layers only), pull and reference")
    per_word_rows, model_level = [], {}
    for m, L in N_LAYERS.items():
        for v, k in SETTINGS.items():
            layers = list(range(L - k + 1, L + 1))
            ref = [f"final_gsm8k_full_{m}_baseline_s{s}" for s in range(3)]
            pul = [f"final_gsm8k_full_{m}_{v}_s{s}" for s in range(3)]
            if not all(r in acc for r in ref + pul):
                continue
            words, _ = word_layer_mean(ref[0], layers)
            R = np.array([word_layer_mean(r, layers)[1] for r in ref])
            P = np.array([word_layer_mean(p, layers)[1] for p in pul])
            d = (P - R).mean(0)
            mu, lo, hi = boot(d)
            pf = signflip(d)
            seeds = [(P[s] - R[s]).mean() for s in range(3)]
            nl = [l for l in layers if l in null_layers(L)]
            exc_p = np.mean([word_layer_mean(p, nl)[1] - word_layer_mean(p, nl, "null_mean")[1] for p in pul], 0)
            exc_r = np.mean([word_layer_mean(r, nl)[1] - word_layer_mean(r, nl, "null_mean")[1] for r in ref], 0)
            ep, er = boot(exc_p), boot(exc_r)
            say(f"    {m:13s} last{k:<3d} ref {R.mean():.3f} pull {P.mean():.3f}  diff {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                f"sign-flip p {pf:.4f}  words down {int(np.sum(d < 0))}/{len(d)}  per seed "
                f"{[round(float(x), 3) for x in seeds]}  | above null: ref {er[0]:+.3f} [{er[1]:+.3f},{er[2]:+.3f}] "
                f"pull {ep[0]:+.3f} [{ep[1]:+.3f},{ep[2]:+.3f}]")
            for w, dw, rw, pw in zip(words, d, R.mean(0), P.mean(0)):
                per_word_rows.append({"model": m, "setting": f"last{k}", "word": w, "ref": rw, "pull": pw, "diff": dw})
            model_level.setdefault(m, []).append(mu)
    # DoRA
    m, L = "qwen2.5-7b", 28
    layers = list(range(L - 3, L + 1))
    ref = [f"final_gsm8k_full_{m}_dora_baseline_s{s}" for s in range(3)]
    pul = [f"final_gsm8k_full_{m}_dora_ta_pull_s{s}" for s in range(3)]
    if all(r in acc for r in ref + pul):
        R = np.array([word_layer_mean(r, layers)[1] for r in ref])
        P = np.array([word_layer_mean(p, layers)[1] for p in pul])
        d = (P - R).mean(0)
        mu, lo, hi = boot(d)
        say(f"    {m:13s} DoRA last4 ref {R.mean():.3f} pull {P.mean():.3f}  diff {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] "
            f"sign-flip p {signflip(d):.4f}  words down {int(np.sum(d < 0))}/{len(d)}")

    with open(OUT.parent / "probe_validate_per_word.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_word_rows[0]))
        w.writeheader()
        w.writerows(per_word_rows)

    # 6. model-level association with the collapse validation (other_pc3)
    say("\n[6] model level (settings averaged): probe drop vs other_pc3 drop (collapse validation run)")
    pts = []
    for m, L in N_LAYERS.items():
        g = []
        for v, k in SETTINGS.items():
            layers = list(range(L - k + 1, L + 1))
            try:
                f = lambda n: np.mean([json.load(open(VAL / f"{n}.json"))["layers"][str(l)]["sep"]["other_pc3"]
                                       for l in layers])
                g.append(np.mean([f(f"final_gsm8k_full_{m}_{v}_s{s}") - f(f"final_gsm8k_full_{m}_baseline_s{s}")
                                  for s in range(3)]))
            except FileNotFoundError:
                g = []
                break
        if g and m in model_level:
            pts.append((m, float(np.mean(model_level[m])), float(np.mean(g))))
    if len(pts) >= 3:
        from scipy.stats import spearmanr
        x, yv = [p[1] for p in pts], [p[2] for p in pts]
        say("    " + "  ".join(f"{m}: probe {a:+.3f}, other_pc3 {b:+.4f}" for m, a, b in pts))
        say(f"    Spearman over {len(pts)} models: {spearmanr(x, yv).correlation:.2f} (descriptive; n = {len(pts)})")
        for i in range(len(pts)):
            xs = [p for j, p in enumerate(x) if j != i]
            ys = [p for j, p in enumerate(yv) if j != i]
            say(f"      without {pts[i][0]}: Spearman {spearmanr(xs, ys).correlation:.2f}")
    (OUT.parent / "probe_validate_report.txt").write_text("\n".join(rep) + "\n")
    print(f"\nreport -> {OUT.parent / 'probe_validate_report.txt'}")


if __name__ == "__main__":
    main()
