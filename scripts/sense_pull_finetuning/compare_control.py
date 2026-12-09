"""Sense-label-agnostic control vs real pull vs reference (llama-3-8b, qwen2.5-7b; last 4 layers; seeds 0-2).
Reads collapse_validate results, the GSM8K official-test CSVs (final_eval_v2) and the control's gradient-norm logs.
Prints everything and writes results/analysis/_finetune/control_summary/report.txt.

    python scripts/sense_pull_finetuning/compare_control.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/analysis/_finetune/collapse_validate"
EV = ROOT / "results/analysis/_finetune/final_eval_v2"
OUT = ROOT / "results/analysis/_finetune/control_summary"
MODELS = {"llama-3-8b": 32, "qwen2.5-7b": 28}
VARIANTS = {"baseline": "reference", "ta_pull": "pull", "ta_pull_shuf": "CONTROL"}
SEEDS = range(3)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def load(m, v, s):
    p = D / f"final_gsm8k_full_{m}_{v}_s{s}.json"
    return json.load(open(p)) if p.exists() else None


def lay(r, layers, f):
    return float(np.mean([f(r["layers"][str(l)]) for l in layers]))


def gsm8k(m, v, s):
    p = EV / f"gsm8k_full__final_gsm8k_full_{m}_{v}_s{s}.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    return 100 * np.mean([int(r["correct_stop"]) for r in rows]), 100 * np.mean([int(r["correct"]) for r in rows])


GEOM = [("same_sense", lambda x: x["same_sense"]), ("diff_sense", lambda x: x["diff_sense"]),
        ("cross_word", lambda x: x["cross_word"]), ("other_tok", lambda x: x["other_tok"]),
        ("norm", lambda x: x["norm"]), ("Sep raw", lambda x: x["sep"]["raw"]),
        ("Sep word", lambda x: x["sep"]["word"]), ("Sep other_pc3", lambda x: x["sep"]["other_pc3"]),
        ("Sep other_pc3_oos", lambda x: x["sep"]["other_pc3_oos"]),
        ("rho (other_pc3)", lambda x: x["residual_ratio"]["other_pc3"])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m, n in MODELS.items():
        rs = {v: [load(m, v, s) for s in SEEDS] for v in VARIANTS}
        missing = [f"{v}_s{s}" for v in VARIANTS for s in SEEDS if rs[v][s] is None]
        say(f"\n==================== {m} ====================")
        if missing:
            say(f"missing collapse results: {missing}")
            continue
        mid = rs["baseline"][0]["middle_layer"]
        hashes = {r["hash_all"] for v in VARIANTS for r in rs[v]}
        say(f"same probe examples in all 9 runs: {len(hashes) == 1}")
        for title, layers in [(f"regularised layers {n - 3}-{n}", list(range(n - 3, n + 1))), (f"middle layer {mid}", [mid])]:
            say(f"\n[geometry] {title}: seed mean (SD over seeds)")
            say(f"    {'':18s}" + "".join(f"{VARIANTS[v]:>24s}" for v in VARIANTS))
            for key, f in GEOM:
                cells = []
                for v in VARIANTS:
                    x = np.array([lay(r, layers, f) for r in rs[v]])
                    cells.append(f"{x.mean():.4g} ({x.std(ddof=1):.2g})")
                say(f"    {key:18s}" + "".join(f"{c:>24s}" for c in cells))

        layers = list(range(n - 3, n + 1))
        say(f"\n[permutation] seed-mean centred Sep, last 4 layers, vs within-word label permutations (one-sided)")
        for v in ["ta_pull", "ta_pull_shuf"]:
            for meth in ["word", "other_pc3", "other_pc3_oos"]:
                obs = np.mean([lay(r, layers, lambda x: x["sep"][meth]) for r in rs[v]])
                null = np.mean([np.mean([r["layers"][str(l)]["perm_means"][meth] for l in layers], axis=0)
                                for r in rs[v]], axis=0)
                p = (1 + np.sum(null >= obs)) / (1 + len(null))
                z = (obs - null.mean()) / null.std()
                say(f"    {VARIANTS[v]:8s} {meth:14s} obs {obs:.4f}  null {null.mean():+.4f} (sd {null.std():.4f})  "
                    f"z {z:5.1f}  p {p:.4f}  (n_perm {len(null)})")

        say(f"\n[paired by seed] last 4 layers: CONTROL - pull, and CONTROL - reference")
        for key, f in [("Sep other_pc3", GEOM[7][1]), ("Sep word", GEOM[6][1]), ("cross_word", GEOM[2][1]),
                       ("norm", GEOM[4][1])]:
            c = np.array([lay(r, layers, f) for r in rs["ta_pull_shuf"]])
            p = np.array([lay(r, layers, f) for r in rs["ta_pull"]])
            b = np.array([lay(r, layers, f) for r in rs["baseline"]])
            say(f"    {key:14s} CONTROL-pull {np.round(c - p, 4).tolist()} mean {np.mean(c - p):+.4f}   "
                f"CONTROL-ref {np.round(c - b, 4).tolist()} mean {np.mean(c - b):+.4f}")

        say(f"\n[GSM8K official test, stop-rule accuracy %] (plain accuracy in brackets)")
        acc = {v: [gsm8k(m, v, s) for s in SEEDS] for v in VARIANTS}
        for v in VARIANTS:
            if any(a is None for a in acc[v]):
                say(f"    {VARIANTS[v]:9s} missing: {[s for s in SEEDS if acc[v][s] is None]}")
                continue
            st = np.array([a[0] for a in acc[v]])
            say(f"    {VARIANTS[v]:9s} seeds {np.round(st, 1).tolist()}  mean {st.mean():.1f} (SD {st.std(ddof=1):.1f})"
                f"  [plain {np.mean([a[1] for a in acc[v]]):.1f}]")
        if all(a is not None for v in VARIANTS for a in acc[v]):
            st = {v: np.array([a[0] for a in acc[v]]) for v in VARIANTS}
            for x, y in [("ta_pull_shuf", "ta_pull"), ("ta_pull_shuf", "baseline"), ("ta_pull", "baseline")]:
                d = st[x] - st[y]
                say(f"    {VARIANTS[x]}-{VARIANTS[y]}: per seed {np.round(d, 1).tolist()}  mean {d.mean():+.1f} "
                    f"(SD {d.std(ddof=1):.1f})")

        say(f"\n[control training] gradient norm before clipping (median per phase) and label statistics")
        for s in SEEDS:
            p = ROOT / "logs" / f"{m}_ta_pull_shuf_s{s}_gradnorm.json"
            if not p.exists():
                say(f"    s{s}: gradient log missing")
                continue
            g = json.load(open(p))
            x = np.array(g["grad_norm_before_clip"])
            say(f"    s{s}: steps {len(x)}  median 1-100 {np.median(x[:100]):.3f}  101-500 {np.median(x[100:500]):.3f}"
                f"  501-end {np.median(x[500:]):.3f}  clipped (>1) {100 * np.mean(x > 1):.0f}%  "
                f"labels changed {100 * g['label_changed_frac']:.1f}%  true different-sense pairs "
                f"{100 * g['true_different_sense_pair_frac']:.1f}%")

    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nreport -> {OUT / 'report.txt'}")


if __name__ == "__main__":
    main()
