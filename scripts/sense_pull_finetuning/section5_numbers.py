"""Authoritative numbers for paper Section 5 (representation geometry), from the collapse_validate result
files only (no model is loaded). Every Section 5 number is taken from this script's output.

Per run and layer set (the regularised layers of a setting, or the middle layer), means over the layers of:
  same_word, cross_word, other_tok (mean cosines), norm (mean target norm), raw Sep, centred Sep
  (other_pc3, other_pc3_oos, word), and the length ratio q = mean ||transformed|| / mean ||h||
  (collapse_validate residual_ratio; NOT Lemma 1's energy ratio rho^2).
Then means and ranges over seeds per model x condition x setting, the pull - reference and pretrained -
reference differences, and 95% bootstrap CIs over the 50 words (10,000 resamples, seed 0) of the seed-mean
centred Sep (other_pc3) for EVERY setting.

    python scripts/sense_pull_finetuning/section5_numbers.py [--dir results/analysis/_finetune/collapse_validate]
Output: <dir>/../section5/{per_run.csv, summary.csv, report.txt}"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
K = {"last4": 4, "last8": 8, "last10": 10}
PULL = {"last4": "ta_pull", "last8": "ta_pull_last8", "last10": "ta_pull_last10"}
Q = ["same_word", "cross_word", "other_tok", "norm", "sep_raw", "sep_pc3", "sep_pc3_oos", "sep_word", "q_pc3"]
CENTRED = {"sep_pc3": "other_pc3", "sep_pc3_oos": "other_pc3_oos", "sep_word": "word"}


def run_file(D, m, cond, s):
    name = f"pretrained_{m}" if cond == "pretrained" else f"final_gsm8k_full_{m}_{cond}_s{s}"
    p = D / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def measures(d, layers):
    L = [d["layers"][str(l)] for l in layers]
    out = {"same_word": np.mean([x["same_word"] for x in L]), "cross_word": np.mean([x["cross_word"] for x in L]),
           "other_tok": np.mean([x["other_tok"] for x in L]), "norm": np.mean([x["norm"] for x in L]),
           "sep_raw": np.mean([x["sep"]["raw"] for x in L]),
           "q_pc3": np.mean([x["residual_ratio"]["other_pc3"] for x in L])}
    for k, meth in CENTRED.items():
        out[k] = np.mean([x["sep"][meth] for x in L])
    out["pw_pc3"] = np.nanmean([np.asarray(x["per_word"]["other_pc3"], float) for x in L], axis=0)  # per word
    return out


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results/analysis/_finetune/collapse_validate"))
    a = ap.parse_args()
    D = Path(a.dir)
    out = D.parent / "section5"
    out.mkdir(parents=True, exist_ok=True)

    conds = []   # (model, setting, condition, seeds)
    for m in MODELS:
        for st in K:
            conds += [(m, st, "pretrained", [0]), (m, st, "baseline", [0, 1, 2]), (m, st, PULL[st], [0, 1, 2])]
        conds.append((m, "last4", "ta_pull", list(range(3, 10))) if m == "llama-3-8b" else None)
    conds = [c for c in conds if c]
    conds += [("qwen2.5-7b", "last4", "dora_baseline", [0, 1, 2]), ("qwen2.5-7b", "last4", "dora_ta_pull", [0, 1, 2])]
    conds += [(m, "last4", "ta_pull_shuf", [0, 1, 2]) for m in ("llama-3-8b", "qwen2.5-7b")]

    per_run, summary, missing = [], {}, []
    for m, st, c, seeds in conds:
        n = MODELS[m]
        sets = {st: list(range(n - K[st] + 1, n + 1)), "middle": [n // 2]}
        tag = c + ("_s3-9" if seeds[0] == 3 else "")
        for where, layers in sets.items():
            rows = []
            for s in seeds:
                d = run_file(D, m, c, s)
                if d is None:
                    missing.append(f"{m} {c} s{s}")
                    continue
                if str(n // 2) != str(d["middle_layer"]):
                    raise SystemExit(f"middle layer mismatch {m}: {d['middle_layer']}")
                r = measures(d, layers)
                rows.append(r)
                per_run.append(dict(model=m, setting=st, layers=where, condition=tag, seed=s,
                                    **{q: r[q] for q in Q}))
            if rows:
                key = (m, st, where, tag)
                summary[key] = {q: (np.mean([r[q] for r in rows]), min(r[q] for r in rows), max(r[q] for r in rows))
                                for q in Q}
                summary[key]["ci_pc3"] = boot_ci(np.nanmean([r["pw_pc3"] for r in rows], axis=0))
                summary[key]["n_seeds"] = len(rows)

    with open(out / "per_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in per_run])
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "setting", "layers", "condition", "n_seeds"] + [f"{q}_{x}" for q in Q for x in
                   ("mean", "min", "max")] + ["pc3_ci_mean", "pc3_ci_lo", "pc3_ci_hi", "pc3_ci_nwords"])
        for (m, st, where, c), v in summary.items():
            w.writerow([m, st, where, c, v["n_seeds"]] + [f"{x:.6g}" for q in Q for x in v[q]]
                       + [f"{x:.6g}" for x in v["ci_pc3"]])

    L = [f"Input: {D}", f"Missing runs: {len(set(missing))} {sorted(set(missing))[:8]}", ""]
    fmt = lambda x: f"{x:.2e}" if abs(x) < 1e-3 and x != 0 else f"{x:.4f}" if abs(x) < 10 else f"{x:.0f}"

    def get(m, st, where, c, q):
        v = summary.get((m, st, where, c))
        return None if v is None else v[q][0]

    for where in ("setting", "middle"):
        L.append(f"=== {'regularised layers of the setting' if where == 'setting' else 'middle layer (L//2)'}: "
                 "seed means, reference -> pull (pretrained in brackets) ===")
        for st in K:
            L.append(f"-- {st}")
            for m in MODELS:
                w_ = st if where == "setting" else "middle"
                parts = []
                for q in Q:
                    ref, pul, pre = (get(m, st, w_, "baseline", q), get(m, st, w_, PULL[st], q),
                                     get(m, st, w_, "pretrained", q))
                    if ref is None or pul is None:
                        continue
                    parts.append(f"{q} {fmt(ref)}->{fmt(pul)} [{fmt(pre) if pre is not None else '-'}]")
                L.append(f"  {m:13s} " + "; ".join(parts))
        L.append("")

    L.append("=== Ranges over the 5 models (seed means), last4 / last8 / last10 ===")
    for st in K:
        for q in Q:
            r = [get(m, st, st, "baseline", q) for m in MODELS]
            p = [get(m, st, st, PULL[st], q) for m in MODELS]
            mr = [get(m, st, "middle", "baseline", q) for m in MODELS]
            mp = [get(m, st, "middle", PULL[st], q) for m in MODELS]
            if None in r + p:
                continue
            L.append(f"  {st:6s} {q:11s} ref {fmt(min(r))}-{fmt(max(r))}  pull {fmt(min(p))}-{fmt(max(p))}   "
                     f"| middle ref {fmt(min(mr))}-{fmt(max(mr))}  pull {fmt(min(mp))}-{fmt(max(mp))}")
    L.append("")
    L.append("=== Extremes over individual pull runs (45 runs, regularised layers) ===")
    P = [r for r in per_run if r["layers"] != "middle" and r["condition"] in PULL.values() and r["seed"] < 3]
    for q, f in (("cross_word", min), ("other_tok", min), ("same_word", min), ("sep_raw", max)):
        x = f(P, key=lambda r: r[q])
        L.append(f"  {f.__name__} {q}: {fmt(x[q])} ({x['model']} {x['setting']} s{x['seed']})  [n runs {len(P)}]")
    L.append("")
    L.append("=== Pretrained - reference (seed-mean reference), regularised layers; max |difference| over models ===")
    for st in K:
        for q in ("cross_word", "other_tok", "sep_raw", "sep_pc3", "norm"):
            d_ = [get(m, st, st, "pretrained", q) - get(m, st, st, "baseline", q) for m in MODELS]
            L.append(f"  {st:6s} {q:10s} " + ", ".join(f"{m} {fmt(x)}" for m, x in zip(MODELS, d_)))
    L.append("")
    L.append("=== 95% bootstrap CI over words of seed-mean centred Sep (other_pc3), regularised layers ===")
    for st in K:
        for m in MODELS:
            for c in ("baseline", PULL[st]):
                v = summary.get((m, st, st, c))
                if v:
                    mu, lo, hi, nw = v["ci_pc3"]
                    L.append(f"  {st:6s} {m:13s} {c:15s} {mu:.4f} [{lo:.4f}, {hi:.4f}]  (words {nw})")
    L.append("")
    L.append("=== Optional groups (regularised layers, last4) ===")
    for c in ("ta_pull_s3-9", "dora_baseline", "dora_ta_pull", "ta_pull_shuf"):
        for m in MODELS:
            v = summary.get((m, "last4", "last4", c))
            if v:
                mu, lo, hi, nw = v["ci_pc3"]
                L.append(f"  {m:13s} {c:14s} n={v['n_seeds']} " + "; ".join(f"{q} {fmt(v[q][0])}" for q in Q)
                         + f"; pc3 CI [{lo:.4f}, {hi:.4f}]")
                vm = summary.get((m, "last4", "middle", c))
                if vm:
                    L.append(f"  {'':13s} {'  middle':14s} " + "; ".join(f"{q} {fmt(vm[q][0])}" for q in
                                                                         ("same_word", "cross_word", "norm", "sep_pc3")))
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
