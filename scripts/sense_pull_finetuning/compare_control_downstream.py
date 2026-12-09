"""Downstream evaluation of the sense-label-agnostic control: 10 choice/short-answer benchmarks + TheoremQA (broad_eval)
and WiC (wic_eval, zero-shot and 4-shot), control vs real pull vs reference (llama-3-8b, qwen2.5-7b; seeds 0-2).
Differences are paired by seed; 95% CI = mean ± t(0.975, 2) * SD / sqrt(3) (3 seeds: wide by construction).

    python scripts/sense_pull_finetuning/compare_control_downstream.py
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results/analysis/_finetune/broad_eval"
W = ROOT / "results/analysis/_finetune/wic_eval"
OUT = ROOT / "results/analysis/_finetune/control_summary"
MODELS = ("llama-3-8b", "qwen2.5-7b")
COND = {"baseline": "reference", "ta_pull": "pull", "ta_pull_shuf": "CONTROL"}
BENCH = ["arc_c", "hellaswag", "piqa", "siqa", "csqa", "obqa", "mmlu", "mmlu_math", "strategyqa", "tydiqa"]
SHORT = ["ARC-C", "HellaS", "PIQA", "SIQA", "CSQA", "OBQA", "MMLU", "MMLU-m", "StratQA", "TyDiQA"]
SEEDS = (0, 1, 2)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def acc_broad(b, name):
    p = E / f"{b}__{name}.csv"
    return float(np.mean([int(r["correct"]) for r in csv.DictReader(open(p))])) * 100 if p.exists() else None


def acc_wic(name, setting):
    p = W / f"{name}.csv"
    if not p.exists():
        return None
    return float(np.mean([int(r["correct"]) for r in csv.DictReader(open(p)) if r["setting"] == setting])) * 100


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = stats.ttest_1samp(d, 0).pvalue
    return f"{d.mean():+5.1f} [{d.mean() - half:+5.1f}, {d.mean() + half:+5.1f}]  per seed " \
           f"{' '.join(f'{v:+.1f}' for v in d)}  (p {p:.2f})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        say(f"\n==================== {m} ====================")
        R = {v: np.array([[acc_broad(b, f"final_gsm8k_full_{m}_{v}_s{s}") for b in BENCH + ["theoremqa"]]
                          for s in SEEDS], dtype=float) for v in COND}
        miss = [f"{v}_s{s}" for v in COND for s in SEEDS if np.isnan(R[v][s][:len(BENCH)]).any()]
        if miss:
            say(f"[benchmarks] missing results: {miss}")
        else:
            say("[benchmarks] accuracy %, mean of 3 seeds (Mean = 10 benchmarks, TheoremQA separate)")
            say(f"    {'':10s}" + "".join(f"{s:>8s}" for s in SHORT) + f"{'Theorem':>9s}{'Mean':>8s}")
            for v in COND:
                x = R[v].mean(0)
                say(f"    {COND[v]:10s}" + "".join(f"{a:8.1f}" for a in x[:-1]) + f"{x[-1]:9.1f}"
                    + f"{R[v][:, :-1].mean():8.1f}")
            mean10 = {v: R[v][:, :-1].mean(1) for v in COND}
            say("  10-benchmark mean, paired by seed: difference [95% CI]")
            for x, y in [("ta_pull_shuf", "baseline"), ("ta_pull", "baseline"), ("ta_pull_shuf", "ta_pull")]:
                say(f"    {COND[x]:>8s} - {COND[y]:9s} {paired(mean10[x], mean10[y])}")
            say("  per benchmark, CONTROL - pull (mean of 3 seeds):  "
                + "  ".join(f"{s} {d:+.1f}" for s, d in zip(SHORT + ['Theorem'],
                                                            (R['ta_pull_shuf'] - R['ta_pull']).mean(0))))
        for setting in ("zero_shot", "four_shot"):
            A = {v: [acc_wic(f"final_gsm8k_full_{m}_{v}_s{s}", setting) for s in SEEDS] for v in COND}
            miss = [f"{v}_s{s}" for v in COND for s in SEEDS if A[v][s] is None]
            if miss:
                say(f"[WiC {setting}] missing results: {miss}")
                continue
            say(f"[WiC {setting}] accuracy %: " + "   ".join(
                f"{COND[v]} {np.mean(A[v]):.1f} (seeds {' '.join(f'{a:.1f}' for a in A[v])})" for v in COND))
            for x, y in [("ta_pull_shuf", "baseline"), ("ta_pull", "baseline"), ("ta_pull_shuf", "ta_pull")]:
                say(f"    {COND[x]:>8s} - {COND[y]:9s} {paired(A[x], A[y])}")
    (OUT / "downstream_report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nreport -> {OUT / 'downstream_report.txt'}")


if __name__ == "__main__":
    main()
