"""Read-only sensitivity analyses requested in the pre-submission review (10 Dec 2026). No model is trained or
loaded, no GPU is used, and no existing file is modified; everything is written to a NEW folder.

Part 1 - Three held-out words with an annotation mismatch (good, lost, board)
    In 3 sentences the first occurrence of the target word (the one extracted) does not carry the SemCor tag of
    the sentence (check_repeated_targets.py). As a conservative sensitivity analysis, the three WHOLE words are
    removed and the summary statistics are recomputed over the remaining 47 words, side by side with the original
    50-word values computed by the same code. The aggregation is unchanged (means over words and layers, seeds
    averaged, the same bootstrap / sign-flip / Holm procedures as in the paper scripts).

    What is reconstructed EXACTLY from the saved per-word outputs (collapse_validate/<run>.json):
      - raw separation, word-centred separation and the decomposition of Eq. (5): every quantity is a per-word
        value computed within the word, so dropping words is exact;
      - other-token PC3 (out-of-sample) separation: centre and directions come from 50 OTHER words, so they do
        not involve the dropped words; dropping words from the mean is exact.
    What is only PARTIALLY reconstructed:
      - other-token PC3 (in-sample, primary): the per-word values are exact, but the centre and the three
        principal directions were estimated from the non-target tokens of all 50 words' sentences and are NOT
        refitted here (hidden states were not saved). The 47-word value is the mean of the saved per-word values.
    What is NOT reconstructed:
      - the permutation tests (the saved null statistics are means over all 50 words; per-word null values were
        not saved) and the pooled cosine similarities (cross-word, other-token), which do not use sense labels
        and are therefore not affected by a label mismatch.
    Linear probes (probe_validate/<run>.csv): per-word, per-layer accuracies and nulls are saved, and every probe is
    fitted within one word, so the 47-word probe statistics are exact. Probe models are NOT refitted.

Part 2 - WiC overlap with the words of the training objective
    Overlap is defined at the level of the WiC target word (the "word" field of val.jsonl, a lemma), lower-cased:
      strict: the WiC word equals the target word of a SemCor word file (lower-cased surface form);
      broad : the WiC word equals that target word OR the head lemma of either of its two SemCor sense labels
              (the part of the synset name before the first '.', e.g. lose.v.02 -> "lose"), so that inflected
              forms such as "lost" are matched to "lose". No other lemmatisation is applied.
    "Objective words" are the 949 SemCor words actually used by the training objective (the inclusion rule of
    load_semantic_data, checked against the training logs: 949 words, 14,796 sentences; "example" is excluded);
    overlap with the 50 held-out words is reported separately. Lexical overlap is NOT data leakage:
    no WiC sentence or label is used in training. The analysis asks whether the WiC results also hold for words
    that the auxiliary objective did not target. For the overlapping and non-overlapping subsets (broad
    definition; strict reported as well): item counts, label counts, reference and pull 4-shot / zero-shot
    accuracy and AUROC, seed-paired differences (pull - reference, 3 seeds), paired t-tests and Holm over the
    15 settings within each subset, exactly as in section6_numbers.py.

    python scripts/sense_pull_finetuning/sensitivity_10dec.py      (from the repository root)
Output: results/analysis/_finetune/sensitivity_10dec_v2/{report.txt, geometry_50_vs_47.csv,
        decomposition_50_vs_47.csv, probe_50_vs_47.csv, wic_items_overlap.csv, wic_overlap_settings.csv,
        summary.json}"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from probe_validate_stats import boot, signflip, null_layers                       # noqa: E402  (unchanged)
from section6_numbers import holm, paired_t, auroc                                  # noqa: E402  (unchanged)
import eval_wic_adapters as ew                                                      # noqa: E402  (item list, unchanged)

F = ROOT / "results/analysis/_finetune"
VAL, PROBE, WIC = F / "collapse_validate", F / "probe_validate", F / "wic_eval"
OUT = F / "sensitivity_10dec_v2"
WORDS_DIR = ROOT / "data/raw/semcor_words"
MODELS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
PULL = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}
SEEDS = [0, 1, 2]
DROP = ["good", "lost", "board"]
REP = []


def say(s=""):
    print(s)
    REP.append(s)


def run(m, v, s):
    return f"final_gsm8k_full_{m}_{v}_s{s}"


def need(p):
    if not p.exists():
        raise SystemExit(f"missing required file: {p}")
    return p


# ---------------------------------------------------------------- Part 1a: geometry and decomposition
_val = {}


def val(name):
    if name not in _val:
        _val[name] = json.load(open(need(VAL / f"{name}.json")))
    return _val[name]


def keep_mask(words, drop):
    missing = [w for w in drop if w not in words]
    if missing:
        raise SystemExit(f"words to drop not found in the word list: {missing}")
    return np.array([w not in drop for w in words])


def per_word(name, layers, meth, drop):
    """Per-word value averaged over the layers (as section5_numbers.measures), restricted to kept words."""
    d = val(name)
    k = keep_mask(d["words"], drop)
    return np.nanmean([np.asarray(d["layers"][str(l)]["per_word"][meth], float) for l in layers], axis=0)[k]


def decomp(name, layers, drop):
    """decompose_sep.stats restricted to kept words (word-layer pairs as units, unchanged formulas)."""
    d = val(name)
    k = keep_mask(d["words"], drop)
    S, R, C = [], [], []
    for l in layers:
        f = d["layers"][str(l)]["factorisation"]
        S += list(np.asarray(f["sep_raw"])[k])
        R += list(np.asarray(f["rho2"])[k])
        C += list(np.asarray(f["sep_c"])[k])
    S, R, C = map(np.asarray, (S, R, C))
    return S.mean(), R.mean(), C.mean()


def part1_geometry():
    say("=== Part 1a. Geometry over 50 vs 47 words (good, lost, board removed); pull runs, regularised layers ===")
    say("  exact: raw, word, other_pc3_oos, decomposition. partial: other_pc3 (directions NOT refitted). "
        "not reconstructed: permutation tests, pooled cosines.")
    geo_rows, dec_rows = [], []
    for m, L in MODELS.items():
        for v, k in PULL.items():
            layers = list(range(L - k + 1, L + 1))
            for tag, drop in (("50", []), ("47", DROP)):
                row = dict(model=m, setting=f"last{k}", words=tag)
                for meth in ("raw", "other_pc3", "other_pc3_oos", "word"):
                    P = np.array([per_word(run(m, v, s), layers, meth, drop) for s in SEEDS])
                    R = np.array([per_word(run(m, "baseline", s), layers, meth, drop) for s in SEEDS])
                    pw = np.nanmean(P, 0)
                    mu, lo, hi = boot(pw)
                    row[f"{meth}_pull"] = mu
                    row[f"{meth}_pull_lo"] = lo
                    row[f"{meth}_pull_hi"] = hi
                    row[f"{meth}_ref"] = float(np.nanmean(R))
                    row[f"{meth}_seed_diffs"] = ";".join(f"{np.nanmean(P[i] - R[i]):+.5f}" for i in range(len(SEEDS)))
                geo_rows.append(row)
                for s in SEEDS:
                    Sr, rr, Cr = decomp(run(m, "baseline", s), layers, drop)
                    Si, ri, Ci = decomp(run(m, v, s), layers, drop)
                    ok = min(Sr, rr, Cr, Si, ri, Ci) > 0
                    tot = np.log(Sr / Si) if ok else np.nan
                    kr, ki = Sr / (rr * Cr), Si / (ri * Ci)
                    dec_rows.append(dict(model=m, setting=f"last{k}", seed=s, words=tag, log_defined=ok,
                                         log_total=tot, share_r=np.log(rr / ri) / tot if ok else np.nan,
                                         share_C=np.log(Cr / Ci) / tot if ok else np.nan,
                                         share_kappa=np.log(kr / ki) / tot if ok else np.nan))
    for tag in ("50", "47"):
        G = [r for r in geo_rows if r["words"] == tag]
        say(f"  [{tag} words] other_pc3 pull {min(r['other_pc3_pull'] for r in G):.3f}-"
            f"{max(r['other_pc3_pull'] for r in G):.3f} (ref {min(r['other_pc3_ref'] for r in G):.3f}-"
            f"{max(r['other_pc3_ref'] for r in G):.3f}); all 15 bootstrap lower bounds > 0: "
            f"{all(r['other_pc3_pull_lo'] > 0 for r in G)} (smallest {min(r['other_pc3_pull_lo'] for r in G):.3f}); "
            f"every seed-paired difference < 0: "
            f"{all(float(x) < 0 for r in G for x in r['other_pc3_seed_diffs'].split(';'))}")
        say(f"  [{tag} words] other_pc3_oos lower bounds > 0: {all(r['other_pc3_oos_pull_lo'] > 0 for r in G)}; "
            f"raw Sep pull max {max(r['raw_pull'] for r in G):.2e}")
        D = [r for r in dec_rows if r["words"] == tag and r["log_defined"]]
        sr = np.array([r["share_r"] for r in D])
        say(f"  [{tag} words] decomposition: log identity defined in {len(D)}/45 runs; share of r median "
            f"{np.median(sr):.3f} (range {sr.min():.3f}-{sr.max():.3f}); share of C median "
            f"{np.median([r['share_C'] for r in D]):.3f}; remainder median {np.median([r['share_kappa'] for r in D]):+.3f}")
    return geo_rows, dec_rows


# ---------------------------------------------------------------- Part 1b: probes
_probe = {}


def probe_rows(name):
    if name not in _probe:
        _probe[name] = {(r["word"], int(r["layer"])): r for r in csv.DictReader(open(need(PROBE / f"{name}.csv")))}
    return _probe[name]


def word_mean(name, layers, drop, key="accuracy"):
    """section6_numbers.word_mean restricted to kept words (same word order: sorted)."""
    rows = probe_rows(name)
    words = sorted({w for (w, _) in rows})
    keep_mask(words, drop)
    vals = []
    for w in words:
        if w in drop:
            continue
        x = [float(rows[(w, l)][key]) for l in layers if (w, l) in rows and rows[(w, l)][key] != ""]
        vals.append(np.mean(x) if x else np.nan)
    return np.array(vals)


def part1_probes():
    say("\n=== Part 1b. Linear probes over 50 vs 47 words (exact; probes not refitted) ===")
    rows = []
    for tag, drop in (("50", []), ("47", DROP)):
        res = []
        for m, L in MODELS.items():
            for v, k in PULL.items():
                layers = list(range(L - k + 1, L + 1))
                A = np.array([word_mean(run(m, v, s), layers, drop) for s in SEEDS])
                B = np.array([word_mean(run(m, "baseline", s), layers, drop) for s in SEEDS])
                d = (A - B).mean(0)
                mu, lo, hi = boot(d)
                nl = [l for l in layers if l in null_layers(L)]
                an = np.mean([word_mean(run(m, v, s), nl, drop) - word_mean(run(m, v, s), nl, drop, "null_mean")
                               for s in SEEDS], 0)
                emu, elo, ehi = boot(an)
                res.append(dict(model=m, setting=f"last{k}", words=tag, n_words=int(np.sum(~np.isnan(d))),
                                ref=float(np.nanmean(B)), pull=float(np.nanmean(A)), diff=mu, lo=lo, hi=hi,
                                p=signflip(d), words_down=int(np.sum(d < 0)), above_null_pull=emu,
                                above_null_lo=elo, above_null_hi=ehi,
                                seed_diffs=";".join(f"{np.nanmean(A[i] - B[i]):+.4f}" for i in range(len(SEEDS)))))
        for r, a in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = float(a)
        rows += res
        say(f"  [{tag} words] diff {min(r['diff'] for r in res):+.3f} to {max(r['diff'] for r in res):+.3f}; "
            f"all CIs exclude 0: {all(r['hi'] < 0 for r in res)}; Holm-significant {sum(r['p_holm'] < 0.05 for r in res)}/15 "
            f"({[r['model'] + ' ' + r['setting'] for r in res if r['p_holm'] >= 0.05]} not); above null "
            f"{min(r['above_null_pull'] for r in res):+.3f} to {max(r['above_null_pull'] for r in res):+.3f}, all lower "
            f"bounds > 0: {all(r['above_null_lo'] > 0 for r in res)}")
    return rows


# ---------------------------------------------------------------- Part 2: WiC overlap
def sense_lemmas():
    """Per SemCor word file: (target word, head lemmas of its two sense labels, used by the training objective).
    'Used by the objective' reproduces the inclusion rule of load_semantic_data (sense_pull_regulariser.py): a
    sentence is usable only if the target word occurs exactly once (find_word_span skips repeated matches); a word
    is used only if at least two senses keep >= 2 usable sentences. Checked below against the training logs
    (949 words, 14,796 sentences); "example" fails the rule because every sentence repeats it in the prefix."""
    import re
    out, n_sent = {}, 0
    for p in sorted(WORDS_DIR.glob("*.json")):
        if p.name == "_manifest.json":
            continue
        d = json.load(open(p))
        t = str(d["target_word"])
        heads = {str(lab).split(".")[0].lower() for lab in set(d["labels"])}
        by = {}
        for s, lab in zip(d["sentences"], d["labels"]):
            if len(re.findall(r"\b" + re.escape(t) + r"\b", s, flags=re.I)) == 1:
                by.setdefault(lab, []).append(s)
        by = {k: v for k, v in by.items() if len(v) >= 2}
        used = len(by) >= 2
        out[p.stem] = (t.lower(), heads, used, sum(len(v) for v in by.values()) if used else 0)
    return out


def part2_wic():
    say("\n=== Part 2. WiC: overlap of WiC target words with the SemCor words of the objective ===")
    items, _, source = ew.load()
    vals = [json.loads(l) for l in open(ew.WIC / "val.jsonl", encoding="utf-8") if l.strip()]
    held = val(run("llama-3-8b", "baseline", 0))["words"]                  # the 50 held-out words (manifest keys)
    for m in MODELS:                                                        # identical in every model
        if val(run(m, "baseline", 0))["words"] != held:
            raise SystemExit(f"held-out word list differs for {m}")
    lem = sense_lemmas()
    obj = {k: v for k, v in lem.items() if k not in set(held) and v[2]}
    skipped = sorted(k for k, v in lem.items() if k not in set(held) and not v[2])
    n_obj_sent = sum(v[3] for v in obj.values())
    if (len(obj), n_obj_sent) != (949, 14796):
        raise SystemExit(f"objective word set does not match the training logs: {len(obj)} words, {n_obj_sent} "
                         f"sentences (expected 949, 14796); skipped {skipped}")
    ho = {k: v for k, v in lem.items() if k in set(held)}
    strict_obj = {v[0] for v in obj.values()}
    broad_obj = strict_obj | {h for v in obj.values() for h in v[1]}
    strict_ho = {v[0] for v in ho.values()}
    broad_ho = strict_ho | {h for v in ho.values() for h in v[1]}
    say(f"  WiC items scored: {len(items)} (4-shot examples from: {source}); SemCor words: {len(lem)} "
        f"(objective {len(obj)} words / {n_obj_sent} sentences, matching the training logs; not used by the "
        f"objective: {skipped}; held-out {len(ho)})")
    say(f"  WiC items whose word is 'example': {sum(str(vals[x['item']]['word']).lower() == 'example' for x in items)}")
    item_rows = []
    for x in items:
        w = str(vals[x["item"]]["word"]).lower()
        item_rows.append(dict(item=x["item"], word=w, gold=x["gold"],
                              overlap_obj_strict=int(w in strict_obj), overlap_obj_broad=int(w in broad_obj),
                              overlap_heldout_strict=int(w in strict_ho), overlap_heldout_broad=int(w in broad_ho)))
    types = {r["word"] for r in item_rows}
    for col in ("overlap_obj_strict", "overlap_obj_broad", "overlap_heldout_strict", "overlap_heldout_broad"):
        n = sum(r[col] for r in item_rows)
        t = len({r["word"] for r in item_rows if r[col]})
        say(f"  {col:23s}: {t}/{len(types)} WiC word types, {n}/{len(item_rows)} items ({100 * n / len(item_rows):.1f}%)")

    by_item = {r["item"]: r for r in item_rows}
    _w = {}

    def wic_sub(name, subset):
        if name not in _w:
            _w[name] = list(csv.DictReader(open(need(WIC / f"{name}.csv"))))
        out = {}
        for st in ("zero_shot", "four_shot"):
            r = [x for x in _w[name] if x["setting"] == st and int(x["item"]) in subset]
            y = np.array([1 - int(x["gold"]) for x in r])                   # 1 = same meaning (as section6_numbers)
            out[st] = dict(acc=100 * np.mean([int(x["correct"]) for x in r]),
                           auc=100 * auroc(y, [float(x["margin"]) for x in r]), n=len(r))
        return out

    set_rows = []
    for defn in ("broad", "strict"):
        col = f"overlap_obj_{defn}"
        subsets = {"all": {r["item"] for r in item_rows},
                   "overlap": {r["item"] for r in item_rows if r[col]},
                   "no_overlap": {r["item"] for r in item_rows if not r[col]}}
        for sub, S in subsets.items():
            if defn == "strict" and sub == "all":
                continue
            yes = sum(1 for i in S if by_item[i]["gold"] == 0)
            say(f"\n  [{defn} / {sub}] {len(S)} items ({yes} same-meaning, {len(S) - yes} different)")
            if yes == 0 or yes == len(S):
                say("    skipped: the subset is empty or has only one label, so AUROC is undefined")
                continue
            for st in ("four_shot", "zero_shot"):
                for met in ("acc", "auc"):
                    rs = []
                    for m in MODELS:
                        for v, k in PULL.items():
                            a = [wic_sub(run(m, v, s), S)[st][met] for s in SEEDS]
                            b = [wic_sub(run(m, "baseline", s), S)[st][met] for s in SEEDS]
                            mu, sd, p, d = paired_t(a, b)
                            rs.append(dict(definition=defn, subset=sub, n_items=len(S), n_same=yes,
                                           n_different=len(S) - yes, setting_eval=st, metric=met, model=m,
                                           layers=f"last{k}", ref=float(np.mean(b)), pull=float(np.mean(a)),
                                           diff=mu, sd=sd, p=p, seed_diffs=";".join(f"{x:+.2f}" for x in d)))
                    for r, a_ in zip(rs, holm([r["p"] for r in rs])):
                        r["p_holm"] = float(a_)
                    set_rows += rs
                    sig = [f"{r['model']} {r['layers']} {r['diff']:+.1f} (Holm {r['p_holm']:.3f})" for r in rs
                           if r["p_holm"] < 0.05]
                    q2 = [r for r in rs if r["model"] == "qwen2-7b"]
                    say(f"    {st} {met}: lower in {sum(r['diff'] < 0 for r in rs)}/15; mean change "
                        f"{np.mean([r['diff'] for r in rs]):+.2f}; Holm-significant: {sig or 'none'}; Qwen2-7B "
                        f"{' / '.join(format(r['diff'], '+.1f') for r in q2)}")
    return item_rows, set_rows


def write(rows, name):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"Inputs: {VAL}, {PROBE}, {WIC}; words removed in Part 1: {DROP}")
    geo, dec = part1_geometry()
    pr = part1_probes()
    items, wset = part2_wic()
    write(geo, "geometry_50_vs_47.csv")
    write(dec, "decomposition_50_vs_47.csv")
    write(pr, "probe_50_vs_47.csv")
    write(items, "wic_items_overlap.csv")
    write(wset, "wic_overlap_settings.csv")
    json.dump(dict(dropped_words=DROP, n_geometry_rows=len(geo), n_decomposition_rows=len(dec),
                   n_probe_rows=len(pr), n_wic_items=len(items), n_wic_setting_rows=len(wset)),
              open(OUT / "summary.json", "w"), indent=1)
    (OUT / "report.txt").write_text("\n".join(REP) + "\n")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
