"""Authoritative numbers for paper Section 6 (sense recoverability and downstream behaviour). Read-only: no model is
loaded; every number is computed from existing per-run result files.

  A. Linear probes   results/analysis/_finetune/probe_validate/<run>.csv   (probe_validate_stats.py scores:
                     word, layer, accuracy, null_mean; null only on the null layers L, L-3, L-9, L//2)
     Same statistics as probe_validate_stats.py (its boot() and signflip(), imported unchanged), plus Holm over the
     15 settings, the middle layer, the control (Holm over its 6 comparisons) and DoRA.
  B. WiC             results/analysis/_finetune/wic_eval/<run>.csv          (eval_wic_adapters.py: per item and setting)
     accuracy and AUROC of the yes-no margin (positive class = same meaning, gold 0), zero-shot and 4-shot;
     seed-paired t-tests, Holm over the 15 settings per metric x setting.
  C. GSM8K           results/analysis/_finetune/final_eval_v2/gsm8k_full__<run>.csv   (eval_final.py)
     stop-rule accuracy (correct_stop), accuracy without the rule (correct), and the continuation rate = share of
     outputs that the stop rule cuts (a new question started after the answer; eval_final.STOP_MARKERS).
  D. Benchmarks      results/analysis/_finetune/broad_aggregate/per_run.csv (aggregate_broad.py)
     change per benchmark over the 15 settings; settings and runs with a positive change.
  E. Summary per model x setting: seed-paired changes in other_pc3 Sep (collapse_validate), probe accuracy,
     WiC 4-shot accuracy, GSM8K stop-rule accuracy and the 11-benchmark mean.

    cd <pipeline>; export PYTHONNOUSERSITE=1; python scripts/sense_pull_finetuning/section6_numbers.py
Output: results/analysis/_finetune/section6/{report.txt, summary_table.csv, *.csv}"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from probe_validate_stats import boot, signflip, null_layers          # noqa: E402  (unchanged statistics)
STOP_MARKERS = ("[Question]", "\nQuestion:", "\n\nQuestion")   # copied unchanged from eval_final.py (the stop rule)


def cut_first_answer(pred):
    """Copied unchanged from eval_final.py: keep only the first answer; cut where a new question starts."""
    cuts = [pred.find(m) for m in STOP_MARKERS if pred.find(m) > 0]
    return pred[:min(cuts)] if cuts else pred

F = ROOT / "results/analysis/_finetune"
PROBE, WIC, GSM, BROAD, VAL = (F / "probe_validate", F / "wic_eval", F / "final_eval_v2",
                               F / "broad_aggregate/per_run.csv", F / "collapse_validate")
OUT = F / "section6"
MODELS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
PULL = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}
CTRL_MODELS = ["llama-3-8b", "qwen2.5-7b"]
SEEDS = [0, 1, 2]
BENCH = ["arc_c", "hellaswag", "piqa", "siqa", "csqa", "obqa", "mmlu", "mmlu_math", "strategyqa", "tydiqa",
         "theoremqa"]
REP, MISSING = [], []


def say(s=""):
    print(s)
    REP.append(s)


def run(m, v, s):
    return f"final_gsm8k_full_{m}_{v}_s{s}"


def holm(p):
    p = np.asarray(p, float)
    order, adj, cur = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        cur = max(cur, min(1.0, (len(p) - i) * p[k]))
        adj[k] = cur
    return adj


def paired_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    p = stats.ttest_rel(a, b).pvalue if len(d) > 1 and np.std(d) > 0 else float("nan")
    return float(d.mean()), float(d.std(ddof=1)) if len(d) > 1 else float("nan"), float(p), d


# ---------------------------------------------------------------- A. probes
_probe = {}


def probe_rows(name):
    if name not in _probe:
        p = PROBE / f"{name}.csv"
        if not p.exists():
            MISSING.append(f"probe {name}")
            _probe[name] = None
        else:
            _probe[name] = {(r["word"], int(r["layer"])): r for r in csv.DictReader(open(p))}
    return _probe[name]


def word_mean(name, layers, key="accuracy"):
    rows = probe_rows(name)
    words = sorted({w for (w, _) in rows})
    vals = []
    for w in words:
        x = [float(rows[(w, l)][key]) for l in layers if (w, l) in rows and rows[(w, l)][key] != ""]
        vals.append(np.mean(x) if x else np.nan)
    return words, np.array(vals)


def probe_pair(m, va, vb, layers, seeds=SEEDS):
    A = np.array([word_mean(run(m, va, s), layers)[1] for s in seeds])
    B = np.array([word_mean(run(m, vb, s), layers)[1] for s in seeds])
    d = (A - B).mean(0)
    mu, lo, hi = boot(d)
    return dict(a=float(np.nanmean(A)), b=float(np.nanmean(B)), diff=mu, lo=lo, hi=hi, p=signflip(d),
                down=int(np.sum(d < 0)), n=int(np.sum(~np.isnan(d))),
                seeds=[float(np.nanmean(A[i] - B[i])) for i in range(len(seeds))])


def above_null(m, v, layers, seeds=SEEDS):
    nl = [l for l in layers if l in null_layers(MODELS[m])]
    x = np.mean([word_mean(run(m, v, s), nl)[1] - word_mean(run(m, v, s), nl, "null_mean")[1] for s in seeds], 0)
    return boot(x), nl


def section_probes():
    say("=== A. Linear probes (accuracy; seeds averaged per word, then layers; 95% bootstrap CI and sign-flip test "
        "over the 50 words) ===")
    nulls = []
    for f in PROBE.glob("final_gsm8k_full_*.csv"):
        nulls += [float(r["null_mean"]) for r in csv.DictReader(open(f)) if r["null_mean"] != ""]
    say(f"empirical null accuracy over all runs, words and null layers: mean {np.mean(nulls):.3f}, 5-95% "
        f"{np.percentile(nulls, 5):.3f}-{np.percentile(nulls, 95):.3f} (n = {len(nulls)})")
    res = []
    for m, L in MODELS.items():
        for v, k in PULL.items():
            layers = list(range(L - k + 1, L + 1))
            r = probe_pair(m, v, "baseline", layers)
            (ep, elo, ehi), nl = above_null(m, v, layers)
            (er, rlo, rhi), _ = above_null(m, "baseline", layers)
            mid = probe_pair(m, v, "baseline", [L // 2])
            res.append((m, k, r, (ep, elo, ehi), (er, rlo, rhi), nl, mid))
    adj = holm([x[2]["p"] for x in res])
    rows = []
    for (m, k, r, ep, er, nl, mid), a in zip(res, adj):
        say(f"  {m:13s} last{k:<3d} ref {r['b']:.3f} pull {r['a']:.3f} diff {r['diff']:+.3f} [{r['lo']:+.3f}, "
            f"{r['hi']:+.3f}] p {r['p']:.4f} Holm {a:.4f} down {r['down']}/{r['n']} seeds "
            f"{[round(x, 3) for x in r['seeds']]} | above null (layers {nl}): ref {er[0]:+.3f} [{er[1]:+.3f},"
            f"{er[2]:+.3f}] pull {ep[0]:+.3f} [{ep[1]:+.3f},{ep[2]:+.3f}] | middle layer diff {mid['diff']:+.3f} "
            f"[{mid['lo']:+.3f}, {mid['hi']:+.3f}] (ref {mid['b']:.3f})")
        rows.append(dict(model=m, setting=f"last{k}", ref=r["b"], pull=r["a"], diff=r["diff"], lo=r["lo"],
                         hi=r["hi"], p=r["p"], p_holm=a, words_down=r["down"], above_null_ref=er[0],
                         above_null_pull=ep[0], above_null_pull_lo=ep[1], middle_diff=mid["diff"],
                         middle_lo=mid["lo"], middle_hi=mid["hi"]))
    say(f"  Holm-significant (0.05): {sum(a < 0.05 for a in adj)}/15; every seed negative: "
        f"{all(max(x[2]['seeds']) < 0 for x in res)}; all CIs exclude 0: {all(x[2]['hi'] < 0 for x in res)}; "
        f"all pull above-null lower bounds > 0: {all(x[3][1] > 0 for x in res)}")
    say(f"  ranges: diff {min(x[2]['diff'] for x in res):+.3f} to {max(x[2]['diff'] for x in res):+.3f}; above null "
        f"ref {min(x[4][0] for x in res):+.3f} to {max(x[4][0] for x in res):+.3f}, pull "
        f"{min(x[3][0] for x in res):+.3f} to {max(x[3][0] for x in res):+.3f}; middle-layer diff "
        f"{min(x[6]['diff'] for x in res):+.3f} to {max(x[6]['diff'] for x in res):+.3f}")
    say("  control (last 4; Holm over the 6 comparisons):")
    cres = []
    for m in CTRL_MODELS:
        layers = list(range(MODELS[m] - 3, MODELS[m] + 1))
        for lab, va, vb in (("control - ref", "ta_pull_shuf", "baseline"), ("pull - ref", "ta_pull", "baseline"),
                            ("control - pull", "ta_pull_shuf", "ta_pull")):
            cres.append((m, lab, probe_pair(m, va, vb, layers)))
        (ec, clo, chi), _ = above_null(m, "ta_pull_shuf", layers)
        say(f"    {m}: control accuracy above null {ec:+.3f} [{clo:+.3f}, {chi:+.3f}]")
    for (m, lab, r), a in zip(cres, holm([x[2]["p"] for x in cres])):
        say(f"    {m:13s} {lab:15s} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p {r['p']:.4f} Holm {a:.4f} "
            f"(accuracies {r['a']:.3f} vs {r['b']:.3f}; seeds {[round(x, 3) for x in r['seeds']]})")
    r = probe_pair("qwen2.5-7b", "dora_ta_pull", "dora_baseline", [25, 26, 27, 28])
    say(f"  DoRA qwen2.5-7b last4: {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] p {r['p']:.4f} down "
        f"{r['down']}/{r['n']}")
    return {(x["model"], x["setting"]): x for x in rows}


# ---------------------------------------------------------------- B. WiC
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    r = stats.rankdata(s)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def wic(name):
    p = WIC / f"{name}.csv"
    if not p.exists():
        MISSING.append(f"wic {name}")
        return None
    rows = list(csv.DictReader(open(p)))
    out = {}
    for st in ("zero_shot", "four_shot"):
        r = [x for x in rows if x["setting"] == st]
        y = np.array([1 - int(x["gold"]) for x in r])           # 1 = same meaning (answer "yes")
        out[st] = dict(acc=100 * np.mean([int(x["correct"]) for x in r]),
                       auc=100 * auroc(y, [float(x["margin"]) for x in r]), n=len(r),
                       items=tuple(sorted(int(x["item"]) for x in r)))
    return out


def section_wic():
    say("\n=== B. WiC (accuracy and AUROC in %, seed-paired pull - reference; Holm over the 15 settings) ===")
    items = set()
    res = {}
    for st in ("four_shot", "zero_shot"):
        for met in ("acc", "auc"):
            rs = []
            for m in MODELS:
                for v, k in PULL.items():
                    a = [wic(run(m, v, s)) for s in SEEDS]
                    b = [wic(run(m, "baseline", s)) for s in SEEDS]
                    if None in a + b:
                        continue
                    items |= {x[st]["items"] for x in a + b}
                    mu, sd, p, d = paired_t([x[st][met] for x in a], [x[st][met] for x in b])
                    rs.append((m, k, np.mean([x[st][met] for x in b]), mu, sd, p, d))
            adj = holm([x[5] for x in rs])
            say(f"  {st} {met}: lower in {sum(x[3] < 0 for x in rs)}/{len(rs)} settings; mean change "
                f"{np.mean([x[3] for x in rs]):+.2f}; Holm-significant {sum(a < 0.05 for a in adj)}")
            for (m, k, ref, mu, sd, p, d), a in zip(rs, adj):
                say(f"    {m:13s} last{k:<3d} ref {ref:5.1f}  change {mu:+5.2f} (SD {sd:.2f}; seeds "
                    f"{' '.join(f'{x:+.1f}' for x in d)})  p {p:.3f}  Holm {a:.3f}")
                res[(m, f"last{k}", st, met)] = mu
    say(f"  scored item sets: {len(items)} distinct ({'identical in every run' if len(items) == 1 else 'DIFFER'}); "
        f"items per setting: {len(next(iter(items)))}")
    say("  control (4-shot accuracy):")
    for m in CTRL_MODELS:
        for lab, va, vb in (("control - ref", "ta_pull_shuf", "baseline"), ("pull - ref", "ta_pull", "baseline"),
                            ("control - pull", "ta_pull_shuf", "ta_pull")):
            a, b = [wic(run(m, va, s)) for s in SEEDS], [wic(run(m, vb, s)) for s in SEEDS]
            if None in a + b:
                continue
            mu, sd, p, d = paired_t([x["four_shot"]["acc"] for x in a], [x["four_shot"]["acc"] for x in b])
            say(f"    {m:13s} {lab:15s} {mu:+.2f} (seeds {' '.join(f'{x:+.1f}' for x in d)}) p {p:.3f}")
    return res


# ---------------------------------------------------------------- C. GSM8K
def conts(rs):
    return " / ".join("%.1f" % r["cont"] for r in rs)


def gsm(name):
    p = GSM / f"gsm8k_full__{name}.csv"
    if not p.exists():
        MISSING.append(f"gsm8k {name}")
        return None
    rows = list(csv.DictReader(open(p)))
    return dict(stop=100 * np.mean([int(r["correct_stop"]) for r in rows]),
                raw=100 * np.mean([int(r["correct"]) for r in rows]),
                cont=100 * np.mean([cut_first_answer(r["pred"]) != r["pred"] for r in rows]), n=len(rows))


def section_gsm8k():
    say("\n=== C. GSM8K (official test set; stop-rule accuracy, %; seed-paired pull - reference; Holm over 15) ===")
    res, rs = {}, []
    for m in MODELS:
        pre = gsm("pretrained" if m == "llama-3-8b" else f"pretrained_{m}")
        ref = [gsm(run(m, "baseline", s)) for s in SEEDS]
        if None in ref:
            continue
        say(f"  {m:13s} pretrained {pre['stop'] if pre else float('nan'):.1f} (continuation "
            f"{pre['cont'] if pre else float('nan'):.1f}%) | reference {np.mean([x['stop'] for x in ref]):.1f} "
            f"(SD {np.std([x['stop'] for x in ref], ddof=1):.1f}; without stop rule "
            f"{np.mean([x['raw'] for x in ref]):.1f}; continuation {conts(ref)}%)")
        for v, k in PULL.items():
            a = [gsm(run(m, v, s)) for s in SEEDS]
            if None in a:
                continue
            mu, sd, p, d = paired_t([x["stop"] for x in a], [x["stop"] for x in ref])
            rs.append((m, k, mu, sd, p, d, [x["cont"] for x in a]))
            res[(m, f"last{k}")] = mu
    for (m, k, mu, sd, p, d, c), a in zip(rs, holm([x[4] for x in rs])):
        say(f"    {m:13s} last{k:<3d} change {mu:+5.1f} (SD {sd:.1f}; seeds {' '.join(f'{x:+.1f}' for x in d)}) "
            f"p {p:.3f} Holm {a:.3f} | continuation {' / '.join(f'{x:.1f}' for x in c)}%")
    with open(OUT / "gsm8k_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "n_items", "acc_stop_rule", "acc_without_rule", "continuation_rate"])
        for p in sorted(GSM.glob("gsm8k_full__*.csv")):
            g = gsm(p.stem.split("__", 1)[1])
            w.writerow([p.stem.split("__", 1)[1], g["n"], f"{g['stop']:.2f}", f"{g['raw']:.2f}", f"{g['cont']:.2f}"])
    say(f"  smallest uncorrected p {min(x[4] for x in rs):.3f}; Holm-significant "
        f"{sum(a < 0.05 for a in holm([x[4] for x in rs]))}/{len(rs)}; changes "
        f"{min(x[2] for x in rs):+.1f} to {max(x[2] for x in rs):+.1f}")
    a = [gsm(run("llama-3-8b", "ta_pull", s)) for s in range(10)]
    b = [gsm(run("llama-3-8b", "baseline", s)) for s in range(10)]
    if None not in a + b:
        mu, sd, p, d = paired_t([x["stop"] for x in a], [x["stop"] for x in b])
        w = stats.wilcoxon([x["stop"] for x in a], [x["stop"] for x in b]).pvalue
        h = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
        say(f"  llama-3-8b last4, seeds 0-9: {mu:+.1f} (SD {sd:.1f}; 95% CI [{mu - h:+.1f}, {mu + h:+.1f}]), above "
            f"reference in {int(np.sum(d > 0))}/10, t p {p:.2f}, Wilcoxon p {w:.2f}")
    else:
        say("  llama-3-8b seeds 3-9: GSM8K files not all present (optional)")
    for m in CTRL_MODELS:
        x = {v: [gsm(run(m, v, s)) for s in SEEDS] for v in ("baseline", "ta_pull", "ta_pull_shuf")}
        if any(None in vv for vv in x.values()):
            continue
        say(f"  control {m}: " + "; ".join(f"{v} {np.mean([y['stop'] for y in vv]):.1f} (SD "
                                           f"{np.std([y['stop'] for y in vv], ddof=1):.1f}; continuation "
                                           f"{conts(vv)}%)" for v, vv in x.items()))
    return res


# ---------------------------------------------------------------- D. benchmarks
def section_benchmarks():
    say("\n=== D. Benchmarks: change per benchmark (points), pull - reference, over the 15 settings ===")
    R = {(r["model"], r["variant"], int(r["seed"])): r for r in csv.DictReader(open(BROAD))}
    res = {}
    for b in BENCH + ["mean11", "mean10"]:
        sets, runs_pos, n_runs = [], 0, 0
        for m in MODELS:
            for v, k in PULL.items():
                d = [float(R[(m, v, s)][b]) - float(R[(m, "baseline", s)][b]) for s in SEEDS]
                sets.append(np.mean(d))
                runs_pos += sum(x > 0 for x in d)
                n_runs += len(d)
                if b == "mean11":
                    res[(m, f"last{k}")] = np.mean(d)
        say(f"  {b:11s} mean change {np.mean(sets):+.2f}  range {min(sets):+.2f} to {max(sets):+.2f}  settings > 0 "
            f"{sum(x > 0 for x in sets)}/15  runs > 0 {runs_pos}/{n_runs}")
    return res


# ---------------------------------------------------------------- E. summary table
def pc3(m, v, s, k):
    p = VAL / f"{run(m, v, s)}.json"
    L = json.load(open(p))["layers"]
    return np.mean([L[str(l)]["sep"]["other_pc3"] for l in range(MODELS[m] - k + 1, MODELS[m] + 1)])


def required_files():
    """Every file the paper's numbers need; the script stops before computing anything if one is missing."""
    req = []
    names = [run(m, v, s) for m in MODELS for v in ["baseline", *PULL] for s in SEEDS]
    names += [run(m, "ta_pull_shuf", s) for m in CTRL_MODELS for s in SEEDS]
    for n in names:
        req += [PROBE / f"{n}.csv", WIC / f"{n}.csv", GSM / f"gsm8k_full__{n}.csv", VAL / f"{n}.json"]
    req += [BROAD]
    return req


def consistency_checks():
    """Duplicates, paired seeds and identical evaluation items across runs (stop on any failure)."""
    bad = []
    words = set()
    for f in sorted(PROBE.glob("final_gsm8k_full_*.csv")):
        rows = list(csv.DictReader(open(f)))
        keys = [(r["word"], r["layer"]) for r in rows]
        if len(keys) != len(set(keys)):
            bad.append(f"probe duplicates in {f.name}")
        words.add(frozenset(r["word"] for r in rows))
    if len(words) != 1:
        bad.append(f"probe word sets differ between runs ({len(words)} sets)")
    wic_items, gsm_n = set(), set()
    for f in sorted(WIC.glob("final_gsm8k_full_*.csv")):
        rows = list(csv.DictReader(open(f)))
        keys = [(r["setting"], r["item"]) for r in rows]
        if len(keys) != len(set(keys)):
            bad.append(f"WiC duplicates in {f.name}")
        wic_items.add(tuple(sorted(keys)))
    if len(wic_items) != 1:
        bad.append(f"WiC item sets differ between runs ({len(wic_items)} sets)")
    for f in sorted(GSM.glob("gsm8k_full__*.csv")):
        rows = list(csv.DictReader(open(f)))
        items = [r["item"] for r in rows]
        if len(items) != len(set(items)):
            bad.append(f"GSM8K duplicates in {f.name}")
        gsm_n.add(len(items))
    if len(gsm_n) != 1:
        bad.append(f"GSM8K item counts differ between runs: {sorted(gsm_n)}")
    say(f"consistency: probe word set {len(next(iter(words)))} words in every run; WiC items "
        f"{len(next(iter(wic_items)))} (setting x item) in every run; GSM8K items {sorted(gsm_n)}")
    return bad


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    miss = [str(p.relative_to(ROOT)) for p in required_files() if not p.exists()]
    if miss:
        sys.exit("STOP: missing required files (" + str(len(miss)) + "):\n  " + "\n  ".join(miss[:40]))
    bad = consistency_checks()
    if bad:
        sys.exit("STOP: consistency check failed:\n  " + "\n  ".join(bad))
    pr = section_probes()
    wi = section_wic()
    gs = section_gsm8k()
    br = section_benchmarks()
    say("\n=== E. Summary per model x setting (seed-paired pull - reference) ===")
    say("  model          setting  d_other_pc3  d_probe  d_WiC4shot  d_GSM8K  d_mean11")
    rows = []
    for m in MODELS:
        for v, k in PULL.items():
            st = f"last{k}"
            dpc3 = np.mean([pc3(m, v, s, k) - pc3(m, "baseline", s, k) for s in SEEDS])
            row = dict(model=m, setting=st, d_other_pc3=dpc3, d_probe=pr[(m, st)]["diff"],
                       d_wic4=wi.get((m, st, "four_shot", "acc"), np.nan), d_gsm8k=gs.get((m, st), np.nan),
                       d_mean11=br[(m, st)])
            rows.append(row)
            say(f"  {m:13s}  {st:6s}  {dpc3:+.4f}     {row['d_probe']:+.3f}   {row['d_wic4']:+6.2f}     "
                f"{row['d_gsm8k']:+5.1f}    {row['d_mean11']:+.2f}")
    with open(OUT / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "probe_settings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(pr.values()))))
        w.writeheader()
        w.writerows(pr.values())
    say(f"\nmissing files: {len(MISSING)} {sorted(set(MISSING))[:20]}")
    (OUT / "report.txt").write_text("\n".join(REP) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
