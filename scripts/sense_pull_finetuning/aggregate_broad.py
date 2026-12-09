"""Benchmark aggregates from the EXISTING broad_eval CSVs (no model is loaded, nothing is re-scored).

Accuracy of a run on a benchmark = mean of the 'correct' column written by eval_broad.py, i.e. exactly
the per-benchmark score of the published evaluations. Reports:
  1. per run: the eleven benchmark accuracies, the 11-benchmark mean (all, equal weights) and the
     historical 10-benchmark mean (all except TheoremQA);
  2. pull - reference, paired by seed, for 5 models x 3 layer settings (paired t-test, Holm over the
     15 settings, separately for each aggregate, as in the JAIR analysis);
  3. control - reference, pull - reference and control - pull, paired by seed (2 models, last 4 layers);
  4. optional runs (DoRA, LLaMA-3-8B seeds 3-9) are listed if their CSVs exist, never required.
Stops with an error if any required benchmark x run CSV is missing or has an unexpected item count.

    cd <repository root>; export PYTHONNOUSERSITE=1; \
    python scripts/sense_pull_finetuning/aggregate_broad.py
Output: results/analysis/_finetune/broad_aggregate/{per_run.csv, paired.csv, report.txt}"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "results/analysis/_finetune/broad_eval"
OUT = ROOT / "results/analysis/_finetune/broad_aggregate"
BENCH = ["arc_c", "hellaswag", "piqa", "siqa", "csqa", "obqa", "mmlu", "mmlu_math", "strategyqa",
         "tydiqa", "theoremqa"]
TEN = [b for b in BENCH if b != "theoremqa"]
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
PULL = {"ta_pull": "last 4", "ta_pull_last8": "last 8", "ta_pull_last10": "last 10"}
CONTROL_MODELS = ["llama-3-8b", "qwen2.5-7b"]
SEEDS = [0, 1, 2]


def run_name(m, v, s):
    return f"final_gsm8k_full_{m}_{v}_s{s}"


def read(b, run):
    p = IN / f"{b}__{run}.csv"
    if not p.exists():
        return None
    with open(p) as f:
        return np.array([int(r["correct"]) for r in csv.DictReader(f)])


def scores(run, required):
    acc, n = {}, {}
    for b in BENCH:
        x = read(b, run)
        if x is None:
            if required:
                MISSING.append(f"{b}__{run}.csv")
            return None
        acc[b], n[b] = 100 * x.mean(), len(x)
    acc["mean11"] = float(np.mean([acc[b] for b in BENCH]))
    acc["mean10"] = float(np.mean([acc[b] for b in TEN]))
    return acc, n


def holm(p):
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def paired(a, b):
    d = np.array(a) - np.array(b)
    t, p = stats.ttest_rel(a, b)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d, d.mean(), d.mean() - h, d.mean() + h, p


MISSING = []
required = [(m, "baseline", s) for m in MODELS for s in SEEDS]
required += [(m, v, s) for m in MODELS for v in PULL for s in SEEDS]
required += [(m, "ta_pull_shuf", s) for m in CONTROL_MODELS for s in SEEDS]
optional = [("llama-3-8b", v, s) for v in ("baseline", "ta_pull") for s in range(3, 10)]
optional += [("qwen2.5-7b", v, s) for v in ("dora_baseline", "dora_ta_pull") for s in SEEDS]

R, N = {}, {}
for key in required:
    r = scores(run_name(*key), True)
    if r:
        R[key], N[key] = r
for key in optional:
    r = scores(run_name(*key), False)
    if r:
        R[key], N[key] = r
if MISSING:
    sys.exit("STOP: missing required CSVs:\n  " + "\n  ".join(MISSING))

counts = {b: sorted({N[k][b] for k in R}) for b in BENCH}           # same items in every run?
bad = {b: c for b, c in counts.items() if len(c) != 1}
if bad:
    sys.exit(f"STOP: item counts differ between runs: {bad}")

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "per_run.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "variant", "seed"] + BENCH + ["mean11", "mean10"])
    for (m, v, s), a in sorted(R.items()):
        w.writerow([m, v, s] + [f"{a[b]:.2f}" for b in BENCH] + [f"{a['mean11']:.3f}", f"{a['mean10']:.3f}"])

lines, rows = [], []
lines.append(f"Inputs: {IN}  (accuracy = mean of 'correct'; no re-scoring)")
lines.append("Items per benchmark (identical in every run): "
             + ", ".join(f"{b} {counts[b][0]}" for b in BENCH))
lines.append(f"Runs read: {len(R)} ({sum(k in R for k in required)} required, "
             f"{sum(k in R for k in optional)} optional)\n")


def block(title, comps, holm_family):
    """comps: list of (label, model, variant_a, variant_b, seeds)."""
    lines.append(title)
    for agg in ("mean11", "mean10"):
        res = []
        for lab, m, va, vb, seeds in comps:
            a = [R[(m, va, s)][agg] for s in seeds]
            b = [R[(m, vb, s)][agg] for s in seeds]
            d, mu, lo, hi, p = paired(a, b)
            res.append((lab, m, va, vb, d, mu, lo, hi, p))
        adj = holm([r[-1] for r in res]) if holm_family else [float("nan")] * len(res)
        lines.append(f"  {agg} ({'11 benchmarks' if agg == 'mean11' else '10 benchmarks, no TheoremQA'})"
                     + (f"; Holm over {len(res)}" if holm_family else ""))
        for (lab, m, va, vb, d, mu, lo, hi, p), pa in zip(res, adj):
            lines.append(f"    {m:13s} {lab:22s} {mu:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  seeds "
                         + " ".join(f"{x:+.2f}" for x in d) + f"  p {p:.3f}"
                         + (f"  Holm {pa:.3f}" if holm_family else ""))
            rows.append([title.strip(), agg, m, va, vb, f"{mu:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                         f"{p:.4f}", "" if not holm_family else f"{pa:.4f}"] + [f"{x:.3f}" for x in d])
    lines.append("")


block("A. Pull - reference (5 models x 3 layer settings, seeds 0-2, paired t)",
      [(f"{PULL[v]} - ref", m, v, "baseline", SEEDS) for m in MODELS for v in PULL], True)
block("B. Control (shuffled labels, last 4) - reference / pull (seeds 0-2, paired t)",
      [(lab, m, va, vb, SEEDS) for m in CONTROL_MODELS for lab, va, vb in
       (("control - ref", "ta_pull_shuf", "baseline"), ("pull - ref", "ta_pull", "baseline"),
        ("control - pull", "ta_pull_shuf", "ta_pull"))], False)
if all(("llama-3-8b", v, s) in R for v in ("baseline", "ta_pull") for s in range(10)):
    block("C. LLaMA-3-8B last 4, seeds 0-9 (optional runs present)",
          [("last 4 - ref", "llama-3-8b", "ta_pull", "baseline", list(range(10)))], False)
if all(("qwen2.5-7b", v, s) in R for v in ("dora_baseline", "dora_ta_pull") for s in SEEDS):
    block("D. DoRA, Qwen2.5-7B last 4 (optional runs present)",
          [("DoRA pull - DoRA ref", "qwen2.5-7b", "dora_ta_pull", "dora_baseline", SEEDS)], False)

# do the two aggregates lead to the same conclusion? (sign and Holm significance, family A)
a11 = [r for r in rows if r[0].startswith("A.") and r[1] == "mean11"]
a10 = [r for r in rows if r[0].startswith("A.") and r[1] == "mean10"]
sign = sum((float(x[5]) > 0) == (float(y[5]) > 0) for x, y in zip(a11, a10))
sig11 = [f"{x[2]} {x[3]}" for x in a11 if float(x[9]) < 0.05]
sig10 = [f"{y[2]} {y[3]}" for y in a10 if float(y[9]) < 0.05]
lines.append(f"Agreement (family A): same sign in {sign}/15 settings; Holm p<0.05 with 11: {sig11 or 'none'}; "
             f"with 10: {sig10 or 'none'}")
lines.append(f"Mean change over the 15 settings: 11-mean {np.mean([float(x[5]) for x in a11]):+.2f}, "
             f"10-mean {np.mean([float(y[5]) for y in a10]):+.2f}")

with open(OUT / "paired.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["family", "aggregate", "model", "variant_a", "variant_b", "mean_diff", "ci_lo", "ci_hi",
                "p", "p_holm", "seed_diffs..."])
    w.writerows(rows)
(OUT / "report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\n-> {OUT}")
