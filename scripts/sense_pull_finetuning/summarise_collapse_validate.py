"""Summary of the validation run: one section per check, written to a text report and CSV files.

    python scripts/sense_pull_finetuning/summarise_collapse_validate.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/analysis/_finetune/collapse_validate"
OUT = ROOT / "results/analysis/_finetune/collapse_validate_summary"
N_LAYERS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
SETTINGS = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}
SEEDS = range(3)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def load(name):
    p = D / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def lay_mean(r, layers, f):
    return float(np.mean([f(r["layers"][str(l)]) for l in layers]))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def word_mean(r, layers, key, sub=None):
    """Per-word values averaged over layers (key: centring method in per_word, or a factorisation field)."""
    vals = []
    for l in layers:
        L = r["layers"][str(l)]
        v = L["per_word"][key] if sub is None else L[sub][key]
        vals.append(np.asarray(v, float))
    return np.nanmean(vals, axis=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {p.stem: json.load(open(p)) for p in D.glob("*.json")}
    say(f"Validation run: {len(runs)} result files in {D}")

    # 7. hashes and truncation
    h = {r["hash_all"] for n, r in runs.items()}
    say(f"\n[7] example hashes: {len(h)} distinct set(s) of probe examples over all runs (1 expected)")
    say(f"[1] truncated targets rejected: {sum(r['n_rejected_truncated'] for r in runs.values())} (probe), "
        f"{sum(r['n_rejected_other_words'] for r in runs.values())} (other-word sentences)")
    say(f"    base-model mismatches: {[n for n, r in runs.items() if r['base_model_matches'] is False]}")

    # 2. permutation tests (seed-mean, per setting), Holm over settings x methods
    say("\n[2] permutation tests: seed-mean centred Sep over the regularised layers vs 1,000 within-word "
        "permutations (the same permutations in every run), one-sided; Holm over all tests below")
    rows, ps = [], []
    for m, L in N_LAYERS.items():
        for v, k in SETTINGS.items():
            layers = list(range(L - k + 1, L + 1))
            rs = [load(f"final_gsm8k_full_{m}_{v}_s{s}") for s in SEEDS]
            if not all(rs):
                continue
            for meth in ["word", "other_pc3", "other_pc3_oos"]:
                obs = np.mean([lay_mean(r, layers, lambda x: x["sep"][meth]) for r in rs])
                null = np.mean([np.mean([r["layers"][str(l)]["perm_means"][meth] for l in layers], axis=0)
                                for r in rs], axis=0)
                p = (1 + np.sum(null >= obs)) / (1 + len(null))
                rows.append({"model": m, "setting": f"last{k}", "method": meth, "observed": obs,
                             "null_mean": float(null.mean()), "null_sd": float(null.std()), "p": p})
                ps.append(p)
    for r, a in zip(rows, holm(ps)):
        r["p_holm"] = float(a)
    for r in rows:
        say(f"    {r['model']:13s} {r['setting']:6s} {r['method']:13s} obs {r['observed']:.4f}  "
            f"null {r['null_mean']:+.4f} (sd {r['null_sd']:.4f})  p {r['p']:.4f}  Holm {r['p_holm']:.4f}")
    say(f"    tests significant after Holm (0.05): {sum(r['p_holm'] < 0.05 for r in rows)}/{len(rows)}")
    write_csv("permutation_tests.csv", rows)

    # 3. seed variability and paired differences
    say("\n[3] seed variability (regularised layers): pull centred Sep (word) per seed; paired pull - reference")
    rows3 = []
    for m, L in N_LAYERS.items():
        for v, k in SETTINGS.items():
            layers = list(range(L - k + 1, L + 1))
            pu = [load(f"final_gsm8k_full_{m}_{v}_s{s}") for s in SEEDS]
            re = [load(f"final_gsm8k_full_{m}_baseline_s{s}") for s in SEEDS]
            if not all(pu) or not all(re):
                continue
            for meth in ["word", "other_pc3"]:
                a = np.array([lay_mean(r, layers, lambda x: x["sep"][meth]) for r in pu])
                b = np.array([lay_mean(r, layers, lambda x: x["sep"][meth]) for r in re])
                d = a - b
                rows3.append({"model": m, "setting": f"last{k}", "method": meth, "pull_seeds": a.round(4).tolist(),
                              "pull_mean": a.mean(), "pull_sd": a.std(ddof=1), "diff_mean": d.mean(),
                              "diff_sd": d.std(ddof=1)})
                say(f"    {m:13s} last{k:<3d} {meth:10s} pull {a.mean():.4f} (seeds {np.round(a, 4).tolist()}, "
                    f"SD {a.std(ddof=1):.4f})  pull-ref {d.mean():+.4f} (SD {d.std(ddof=1):.4f})")
    write_csv("seed_variability.csv", rows3)

    # 4. float16 vs float32
    say("\n[4] float16 vs float32 (same adapters, regularised layers of last 4)")
    for name in sorted(n for n in runs if n.endswith("_fp32")):
        a, b = runs[name[:-5]] if name[:-5] in runs else None, runs[name]
        if a is None:
            continue
        L = N_LAYERS[b["model"]]
        layers = list(range(L - 3, L + 1))
        say(f"    {name[:-5]}: dtypes fp16 run {a.get('dtypes')} | fp32 run {b.get('dtypes')}")
        for key, f in [("sep raw", lambda x: x["sep"]["raw"]), ("sep word", lambda x: x["sep"]["word"]),
                       ("sep other_pc3", lambda x: x["sep"]["other_pc3"]),
                       ("rho (word)", lambda x: x["residual_ratio"]["word"]), ("norm", lambda x: x["norm"]),
                       ("same_word", lambda x: x["same_word"]), ("cross_word", lambda x: x["cross_word"])]:
            x16, x32 = lay_mean(a, layers, f), lay_mean(b, layers, f)
            say(f"    {name[:-5]:42s} {key:14s} fp16 {x16:.6g}  fp32 {x32:.6g}  "
                f"relative difference {(x32 - x16) / abs(x32) if x32 else float('nan'):+.3f}")

    # 5. out-of-sample centring
    say("\n[5a] global out-of-sample centring: paired difference (out-of-sample - in-sample) over words, "
        "regularised layers of last 4, seed mean; 95% bootstrap CI over words")
    for m, L in N_LAYERS.items():
        layers = list(range(L - 3, L + 1))
        for v in ["baseline", "ta_pull"]:
            rs = [load(f"final_gsm8k_full_{m}_{v}_s{s}") for s in SEEDS]
            if not all(rs):
                continue
            for ins, oos in [("other_pc3", "other_pc3_oos"), ("other_mean", "other_mean_oos"), ("global", "global_oos")]:
                d = np.mean([word_mean(r, layers, oos) - word_mean(r, layers, ins) for r in rs], axis=0)
                mu, lo, hi = boot_ci(d)
                say(f"    {m:13s} {v:9s} {oos:15s} - {ins:11s} {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    say("\n[5b] word-level cross-fitting (split halves): out-of-sample - in-sample on the same halves, "
        "last 4, seed mean, 95% bootstrap CI over words")
    for m, L in N_LAYERS.items():
        layers = list(range(L - 3, L + 1))
        for v in ["baseline", "ta_pull"]:
            rs = [load(f"final_gsm8k_full_{m}_{v}_s{s}") for s in SEEDS]
            if not all(rs):
                continue
            x = np.mean([np.nanmean([r["layers"][str(l)]["word_xfit"]["oos"] for l in layers], axis=0) for r in rs], 0)
            y = np.mean([np.nanmean([r["layers"][str(l)]["word_xfit"]["in_sample_same_halves"] for l in layers], axis=0)
                         for r in rs], 0)
            mu, lo, hi = boot_ci(x - y)
            say(f"    {m:13s} {v:9s} oos {np.nanmean(x):.4f} in-sample {np.nanmean(y):.4f}  "
                f"diff {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]  words {int(np.sum(~np.isnan(x - y)))}")
            sp = rs[0]["layers"][str(layers[0])].get("word_spare")
            if sp:
                xs = np.mean([np.mean([r["layers"][str(l)]["word_spare"]["oos"] for l in layers], 0) for r in rs], 0)
                ys = np.mean([np.mean([r["layers"][str(l)]["word_spare"]["in_sample"] for l in layers], 0) for r in rs], 0)
                say(f"    {'':13s} {'':9s} spare-sentence words ({len(xs)}): oos {xs.mean():.4f} in-sample {ys.mean():.4f}")

    # 6. shared-reference centring
    say("\n[6] shared-reference centring (directions estimated in the reference run of the same seed), "
        "pull runs, last 4, seed mean")
    for m, L in N_LAYERS.items():
        layers = list(range(L - 3, L + 1))
        rs = [load(f"final_gsm8k_full_{m}_ta_pull_s{s}") for s in SEEDS]
        if not all(rs) or "ref_other_pc3" not in rs[0]["layers"][str(layers[0])]["sep"]:
            continue
        parts = []
        for meth in ["global", "ref_global", "other_pc3", "ref_other_pc3"]:
            parts.append(f"{meth} {np.mean([lay_mean(r, layers, lambda x: x['sep'][meth]) for r in rs]):.4f}")
        say(f"    {m:13s} " + "  ".join(parts))

    # 8. per-word factorisation and assumptions
    say("\n[8] per-word factorisation Sep = rho^2 Sep_c (word level, then averaged like the reported Sep) "
        "and assumption checks A1, A2; all layers")
    groups = {"pretrained": [], "reference": [], "pull_lora": [], "pull_dora": [], "reference_dora": []}
    for n, r in runs.items():
        if n.endswith("_fp32"):
            continue
        g = ("pretrained" if n.startswith("pretrained") else "pull_dora" if "dora_ta_pull" in n else
             "reference_dora" if "dora_baseline" in n else "pull_lora" if "ta_pull" in n else "reference")
        groups[g].append(r)
    rows8 = []
    for g, rs in groups.items():
        if not rs:
            continue
        ratio, abs_err, rel_err, a1m, a1x, cv = [], [], [], [], [], []
        small = []
        for r in rs:
            for l, x in r["layers"].items():
                fz = x["factorisation"]
                meas = np.nanmean(fz["sep_raw"])
                pred = np.nanmean(fz["sep_pred"])
                ratio.append(meas / pred if pred else np.nan)
                abs_err.append(abs(meas - pred))
                rel_err.append(abs(meas - pred) / abs(meas) if meas else np.nan)
                if abs(meas) < 1e-4:
                    small.append(abs(meas - pred) / abs(meas) if meas else np.nan)
                a1m += fz["a1_mean"]
                a1x += fz["a1_max"]
                cv += fz["cv_len"]
        q = lambda v: np.nanpercentile(v, [5, 50, 95]).round(4).tolist()
        say(f"    {g:15s} layer-runs {len(ratio):4d}  measured/predicted median {np.nanmedian(ratio):.3f} "
            f"5-95% {q(ratio)}  |relative error| median {np.nanmedian(rel_err):.3f} 95% {np.nanpercentile(rel_err, 95):.3f}"
            f"  near-zero (|Sep|<1e-4): n {len(small)} median rel. error {np.nanmedian(small) if small else float('nan'):.3f}")
        say(f"    {'':15s} A1 mean |cos(m, e_i)| per word 5/50/95%: {q(a1m)}   max per word: {q(a1x)}")
        say(f"    {'':15s} A2 CV of lengths per word 5/50/95%: {q(cv)}")
        rows8.append({"group": g, "n": len(ratio), "ratio_median": np.nanmedian(ratio),
                      "relerr_median": np.nanmedian(rel_err), "relerr_95": np.nanpercentile(rel_err, 95),
                      "a1_mean_median": np.nanmedian(a1m), "a1_max_median": np.nanmedian(a1x),
                      "cv_median": np.nanmedian(cv)})
    write_csv("factorisation.csv", rows8)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nreport -> {OUT / 'report.txt'}")


def write_csv(name, rows):
    if not rows:
        return
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
