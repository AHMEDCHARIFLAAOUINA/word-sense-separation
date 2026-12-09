"""CONTROL runs (shuffled labels, last 4): permutation tests with 10,000 permutations, same protocol as
summarise_perm10k.py: seed-mean centred Sep over the regularised layers against the seed-mean of the same 10,000
within-word permutations; one-sided; Holm over the 6 control tests (2 models x 3 centring methods), a family
separate from the 45 tests of the pull runs.
Every test is reported, significant or not. Also checks that the observed values equal those of the
1,000-permutation run (the observed statistic does not depend on the number of permutations).

    python scripts/sense_pull_finetuning/summarise_perm10k_control.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/analysis/_finetune/collapse_validate_perm10k"
D1 = ROOT / "results/analysis/_finetune/collapse_validate"
N_LAYERS = {"llama-3-8b": 32, "qwen2.5-7b": 28}
SETTINGS = {"ta_pull_shuf": 4}
METHODS = ["word", "other_pc3", "other_pc3_oos"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def main():
    rows, ps, maxdiff = [], [], 0.0
    for m, L in N_LAYERS.items():
        for v, k in SETTINGS.items():
            layers = list(range(L - k + 1, L + 1))
            rs = [json.load(open(D / f"final_gsm8k_full_{m}_{v}_s{s}.json")) for s in range(3)]
            r1 = [json.load(open(D1 / f"final_gsm8k_full_{m}_{v}_s{s}.json")) for s in range(3)]
            assert all(r["n_perm"] == 10000 for r in rs)
            for meth in METHODS:
                obs = float(np.mean([np.mean([r["layers"][str(l)]["sep"][meth] for l in layers]) for r in rs]))
                obs1 = float(np.mean([np.mean([r["layers"][str(l)]["sep"][meth] for l in layers]) for r in r1]))
                maxdiff = max(maxdiff, abs(obs - obs1))
                null = np.mean([np.mean([r["layers"][str(l)]["perm_means"][meth] for l in layers], axis=0)
                                for r in rs], axis=0)
                p = (1 + np.sum(null >= obs)) / (1 + len(null))
                rows.append({"model": m, "setting": f"last{k}", "method": meth, "observed": obs,
                             "null_mean": float(null.mean()), "null_sd": float(null.std()),
                             "z": (obs - null.mean()) / null.std(), "n_null_ge_obs": int(np.sum(null >= obs)),
                             "p": p})
                ps.append(p)
    for r, a in zip(rows, holm(ps)):
        r["p_holm"] = float(a)
    print("10,000 within-word permutations; one-sided; Holm over the 6 control tests")
    for r in rows:
        print(f"  {r['model']:13s} {r['setting']:6s} {r['method']:13s} obs {r['observed']:.4f}  null {r['null_mean']:+.4f}"
              f" (sd {r['null_sd']:.4f})  z {r['z']:5.1f}  null>=obs {r['n_null_ge_obs']:5d}  p {r['p']:.5f}"
              f"  Holm {r['p_holm']:.5f}{'' if r['p_holm'] < 0.05 else '   NOT significant'}")
    print(f"significant after Holm (0.05): {sum(r['p_holm'] < 0.05 for r in rows)}/{len(rows)}")
    print(f"largest difference of the observed values from the 1,000-permutation run: {maxdiff:.2e} (expected 0)")
    out = ROOT / "results/analysis/_finetune/perm10k_control_tests.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
