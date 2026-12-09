"""Per-run decomposition of the decline in raw sense separation (paper Section 3, Eqs. 4-5), from the
collapse_validate result files. No model is loaded.

For an intervened run and its same-seed reference, over the SAME 50 words and the SAME layers (the layer
setting's regularised layers), with word-layer pairs as units (n = 50 x number of layers):
    S = mean raw Sep_w          (factorisation.sep_raw = per-word raw separation)
    r = mean rho_w^2            (normalised residual energy of word-centred residuals)
    C = mean C_w                (separation of word-centred residuals, factorisation.sep_c)
    additive  S = r*C + Delta,  Delta = Cov(rho^2, C) + mean(S_w - rho_w^2 C_w)        (Eq. 4)
    kappa = S / (r*C)
    log(S_ref/S_int) = log(r_ref/r_int) + log(C_ref/C_int) + log(kappa_ref/kappa_int)   (Eq. 5)
The log identity is used only if S, r, C are positive in both runs; shares = term / log(S_ref/S_int)
(an accounting decomposition of the observed log reduction, not a causal attribution).
Checks: positivity; reconstruction of the additive identity and of the log identity (|error| < 1e-9).

    python scripts/sense_pull_finetuning/decompose_sep.py [--dir results/analysis/_finetune/collapse_validate]
Output: <dir>/../decomposition/{per_run.csv, report.txt}"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
SETTINGS = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}


def stats(path, layers):
    d = json.load(open(path))["layers"]
    S, R, C = [], [], []
    for l in layers:
        f = d[str(l)]["factorisation"]
        S += f["sep_raw"]
        R += f["rho2"]
        C += f["sep_c"]
    S, R, C = map(np.asarray, (S, R, C))
    s, r, c = S.mean(), R.mean(), C.mean()
    cov = np.mean((R - r) * (C - c))
    dev = np.mean(S - R * C)
    delta = cov + dev
    return dict(S=s, r=r, C=c, cov=cov, dev=dev, delta=delta, n=len(S),
                add_err=abs(s - (r * c + delta)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results/analysis/_finetune/collapse_validate"))
    a = ap.parse_args()
    D = Path(a.dir)
    out = D.parent / "decomposition"
    out.mkdir(parents=True, exist_ok=True)

    jobs = []   # (group, model, setting, seed, int_file, ref_file)
    for m, n in MODELS.items():
        for v, k in SETTINGS.items():
            for s in range(3):
                jobs.append(("main45", m, v, s, f"final_gsm8k_full_{m}_{v}_s{s}", f"final_gsm8k_full_{m}_baseline_s{s}"))
    for s in range(3, 10):
        jobs.append(("llama_seeds3-9", "llama-3-8b", "ta_pull", s, f"final_gsm8k_full_llama-3-8b_ta_pull_s{s}",
                     f"final_gsm8k_full_llama-3-8b_baseline_s{s}"))
    for s in range(3):
        jobs.append(("dora", "qwen2.5-7b", "ta_pull", s, f"final_gsm8k_full_qwen2.5-7b_dora_ta_pull_s{s}",
                     f"final_gsm8k_full_qwen2.5-7b_dora_baseline_s{s}"))
    for s in range(3):
        for m in ("llama-3-8b", "qwen2.5-7b"):
            jobs.append(("control", m, "ta_pull_shuf", s, f"final_gsm8k_full_{m}_ta_pull_shuf_s{s}",
                         f"final_gsm8k_full_{m}_baseline_s{s}"))

    rows, missing = [], []
    for g, m, v, s, fi, fr in jobs:
        pi, pr = D / f"{fi}.json", D / f"{fr}.json"
        if not (pi.exists() and pr.exists()):
            missing.append(fi if not pi.exists() else fr)
            continue
        n = MODELS[m]
        k = SETTINGS.get(v, 4)
        layers = list(range(n - k + 1, n + 1))
        ref, itv = stats(pr, layers), stats(pi, layers)
        row = dict(group=g, model=m, setting=f"last{k}", variant=v, seed=s, n_units=itv["n"])
        for tag, st in (("ref", ref), ("int", itv)):
            for q in ("S", "r", "C", "delta", "cov", "dev", "add_err"):
                row[f"{q}_{tag}"] = st[q]
            row[f"kappa_{tag}"] = st["S"] / (st["r"] * st["C"]) if st["r"] * st["C"] != 0 else np.nan
            row[f"rC_share_{tag}"] = st["r"] * st["C"] / st["S"] if st["S"] != 0 else np.nan
        ok = all(row[f"{q}_{t}"] > 0 for q in ("S", "r", "C") for t in ("ref", "int"))
        row["log_defined"] = ok
        if ok:
            tot = np.log(row["S_ref"] / row["S_int"])
            tr = np.log(row["r_ref"] / row["r_int"])
            tc = np.log(row["C_ref"] / row["C_int"])
            tk = np.log(row["kappa_ref"] / row["kappa_int"])
            row.update(log_total=tot, log_r=tr, log_C=tc, log_kappa=tk, recon_err=abs(tot - (tr + tc + tk)),
                       share_r=tr / tot, share_C=tc / tot, share_kappa=tk / tot)
        rows.append(row)

    keys = list(rows[0].keys()) + [k for k in ("log_total", "log_r", "log_C", "log_kappa", "recon_err",
                                               "share_r", "share_C", "share_kappa") if k not in rows[0]]
    with open(out / "per_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})

    L = [f"Input: {D}", f"Missing files: {len(missing)} {missing[:6]}"]
    for g in ("main45", "llama_seeds3-9", "dora", "control"):
        G = [r for r in rows if r["group"] == g]
        if not G:
            L.append(f"\n[{g}] no runs found")
            continue
        ok = [r for r in G if r["log_defined"]]
        L.append(f"\n[{g}] runs {len(G)}; log identity defined in {len(ok)}/{len(G)}")
        L.append(f"  max additive reconstruction error {max(max(r['add_err_ref'], r['add_err_int']) for r in G):.2e}; "
                 f"max log reconstruction error {max([r['recon_err'] for r in ok] or [0]):.2e}")
        if ok:
            for q in ("share_r", "share_C", "share_kappa"):
                x = np.array([r[q] for r in ok])
                L.append(f"  {q:12s} median {np.median(x):.3f}  min {x.min():.3f}  max {x.max():.3f}  "
                         f"5-95% [{np.percentile(x, 5):.3f}, {np.percentile(x, 95):.3f}]")
            x = np.array([r["log_total"] for r in ok])
            L.append(f"  log(S_ref/S_int) median {np.median(x):.2f} (range {x.min():.2f}-{x.max():.2f})")
            for t in ("ref", "int"):
                x = np.array([r[f"kappa_{t}"] for r in ok])
                L.append(f"  kappa_{t} median {np.median(x):.3f} (range {x.min():.3f}-{x.max():.3f})")
        L.append("  per model x setting (seed means): share_r / share_C / share_kappa ; r_ref->r_int ; C_ref->C_int")
        for m in MODELS:
            for st in ("last4", "last8", "last10"):
                H = [r for r in ok if r["model"] == m and r["setting"] == st]
                if H:
                    f = lambda q: np.mean([r[q] for r in H])
                    L.append(f"    {m:13s} {st:6s} {f('share_r'):.3f} / {f('share_C'):.3f} / {f('share_kappa'):+.3f} ; "
                             f"{f('r_ref'):.3f}->{f('r_int'):.2e} ; {f('C_ref'):.3f}->{f('C_int'):.3f}")
        bad = [f"{r['model']} {r['setting']} s{r['seed']}" for r in G if not r["log_defined"]]
        if bad:
            L.append(f"  log identity NOT defined (a quantity <= 0): {bad}")
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
