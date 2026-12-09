"""Linear probe on the sense-label-agnostic control (stage 2, CPU): scores the control's probe features with the
unchanged probe code (probe_validate_stats.score_run: 28 Oct classifier, N_PERM label permutations on the null
layers) and compares control, real pull and reference per word (llama-3-8b and qwen2.5-7b, last 4 layers, seeds 0-2).

Needs: results/analysis/_finetune/probe_features/final_gsm8k_full_<m>_ta_pull_shuf_s<s>.npz (probe_features.py)
and the cached per-run CSVs of the reference and pull runs in results/analysis/_finetune/probe_validate/.
Writes the control CSVs to the same cache folder and the report to probe_validate/control_probe_report.txt.

    OMP_NUM_THREADS=1 python scripts/sense_pull_finetuning/compare_control_probe.py --jobs 40
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_validate_stats as pvs   # noqa: E402  (scoring and statistics, unchanged)

MODELS = {"llama-3-8b": 32, "qwen2.5-7b": 28}
COND = {"baseline": "reference", "ta_pull": "pull", "ta_pull_shuf": "CONTROL"}
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def load_or_score(name, jobs, n_perm):
    cache = pvs.OUT / f"{name}.csv"
    if not cache.exists():
        feat = pvs.FEAT / f"{name}.npz"
        if not feat.exists():
            return None
        rows, h = pvs.score_run(feat, jobs, n_perm)
        for r in rows:
            r["hash"] = h
        pvs.OUT.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"  scored {name}", flush=True)
    rows = list(csv.DictReader(open(cache)))
    return {(r["word"], int(r["layer"])): r for r in rows}


def wmean(acc, layers, key="accuracy"):
    words = sorted({w for (w, _) in acc})
    return words, np.array([np.nanmean([float(acc[(w, l)][key]) for l in layers if acc[(w, l)][key] != ""])
                            for w in words])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n-perm", type=int, default=pvs.N_PERM)
    a = ap.parse_args()
    tests = []
    for m, L in MODELS.items():
        say(f"\n==================== {m} ====================")
        acc = {v: [load_or_score(f"final_gsm8k_full_{m}_{v}_s{s}", a.jobs, a.n_perm) for s in range(3)] for v in COND}
        miss = [f"{v}_s{s}" for v in COND for s in range(3) if acc[v][s] is None]
        if miss:
            say(f"missing (no cached CSV and no features): {miss}")
            continue
        hashes = {next(iter(x.values()))["hash"] for v in COND for x in acc[v]}
        say(f"same sentences in all 9 runs: {len(hashes) == 1}")
        last4 = list(range(L - 3, L + 1))
        mid = L // 2
        words = wmean(acc["baseline"][0], last4)[0]
        M = {v: np.array([wmean(x, last4)[1] for x in acc[v]]) for v in COND}   # [seed, word]
        say(f"\n[accuracy] last 4 layers, mean over words (per seed) | middle layer {mid}")
        for v in COND:
            mm = np.array([wmean(x, [mid])[1] for x in acc[v]])
            say(f"    {COND[v]:9s} {M[v].mean():.3f}  seeds {np.round(M[v].mean(1), 3).tolist()}  | middle {mm.mean():.3f}")
        say("\n[paired per word] seeds averaged first; 95% bootstrap CI and two-sided sign-flip test over words")
        for x, y in [("ta_pull_shuf", "baseline"), ("ta_pull", "baseline"), ("ta_pull_shuf", "ta_pull")]:
            d = (M[x] - M[y]).mean(0)
            mu, lo, hi = pvs.boot(d)
            p = pvs.signflip(d)
            tests.append((m, f"{COND[x]}-{COND[y]}", p))
            say(f"    {COND[x]:>8s} - {COND[y]:9s} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]  sign-flip p {p:.4f}  "
                f"words down {int(np.sum(d < 0))}/{len(d)}  per seed {np.round((M[x] - M[y]).mean(1), 3).tolist()}")
        nl = [l for l in last4 if l in pvs.null_layers(L)]
        say(f"\n[above the empirical null] layers {nl}: accuracy - permutation null ({a.n_perm} permutations), "
            f"seeds averaged, bootstrap CI over words")
        for v in COND:
            e = np.mean([wmean(x, nl)[1] - wmean(x, nl, "null_mean")[1] for x in acc[v]], 0)
            nm = np.mean([wmean(x, nl, "null_mean")[1] for x in acc[v]])
            mu, lo, hi = pvs.boot(e)
            say(f"    {COND[v]:9s} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]   (null accuracy mean {nm:.3f})")
    if tests:
        say("\n[Holm] over all paired tests above")
        for (m, c, p), ph in zip(tests, holm([t[2] for t in tests])):
            say(f"    {m:13s} {c:20s} p {p:.4f}  Holm {ph:.4f}")
    out = pvs.OUT / "control_probe_report.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
