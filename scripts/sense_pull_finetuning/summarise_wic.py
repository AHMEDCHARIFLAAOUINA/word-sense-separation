"""Summary of experiment 2 (WiC on the saved adapters). Reads only
results/analysis/_finetune/wic_eval/*.csv and writes
results/analysis/_finetune/wic_summary.csv (+ prints the table).

Per model and layer setting: 4-shot accuracy and AUROC of the yes-no margin (zero-shot and 4-shot)
for the pretrained model, the 3 reference runs and the 3 pull runs of the same seeds (seeds 0-2),
with the seed-paired difference pull - reference and a paired t-test; Holm over the 15 settings.
For llama-3-8b with the last 4 layers, the 10-seed comparison is printed as well.
    python scripts/sense_pull_finetuning/summarise_wic.py
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2] if len(sys.argv) < 2 else Path(sys.argv[1])
IN = ROOT / "results/analysis/_finetune/wic_eval"
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
K = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}

stats = {}
for f in glob.glob(str(IN / "*.csv")):
    d = pd.read_csv(f)
    run = d.run.iloc[0]
    m = re.match(r"final_gsm8k_full_(.+?)_(baseline|ta_pull(?:_last\d+)?)_s(\d+)$", run)
    model, kind, seed = (m.group(1), m.group(2), int(m.group(3))) if m else (d.model.iloc[0], "pretrained", -1)
    r = {}
    for s, g in d.groupby("setting"):
        r[f"acc_{s}"] = g.correct.mean()
        r[f"yes_{s}"] = (g.pred == 0).mean()
        r[f"auc_{s}"] = roc_auc_score(1 - g.gold, g.margin)
    r["n_items"] = d.item.nunique()
    stats[(model, kind, seed)] = r
print(f"{len(stats)} runs; items per run: {sorted({v['n_items'] for v in stats.values()})}")

MEAS = ["acc_four_shot", "auc_four_shot", "auc_zero_shot"]
rows = []
for model in MODELS:
    pre = stats[(model, "pretrained", -1)]
    for kind, k in K.items():
        row = dict(model=model, k=k)
        for ms in MEAS:
            b = np.array([stats[(model, "baseline", s)][ms] for s in range(3)])
            p = np.array([stats[(model, kind, s)][ms] for s in range(3)])
            row.update({f"{ms}_pre": pre[ms], f"{ms}_base": b.mean(), f"{ms}_pull": p.mean(),
                        f"{ms}_diff": (p - b).mean(), f"{ms}_sd": (p - b).std(ddof=1),
                        f"{ms}_p": ttest_rel(p, b).pvalue})
        row["yes_four_shot_base"] = np.mean([stats[(model, "baseline", s)]["yes_four_shot"] for s in range(3)])
        row["yes_four_shot_pull"] = np.mean([stats[(model, kind, s)]["yes_four_shot"] for s in range(3)])
        rows.append(row)
S = pd.DataFrame(rows)
for ms in MEAS:   # Holm over the 15 settings
    order = S[f"{ms}_p"].sort_values()
    h = np.maximum.accumulate([min(1, p * (len(order) - i)) for i, p in enumerate(order)])
    S.loc[order.index, f"{ms}_holm"] = h
S.to_csv(IN.parent / "wic_summary.csv", index=False)

pd.set_option("display.width", 240)
for ms, lab in [("acc_four_shot", "4-shot accuracy"), ("auc_four_shot", "4-shot AUROC"), ("auc_zero_shot", "zero-shot AUROC")]:
    print(f"\n=== {lab}")
    t = S[["model", "k", f"{ms}_pre", f"{ms}_base", f"{ms}_pull", f"{ms}_diff", f"{ms}_sd", f"{ms}_p", f"{ms}_holm"]]
    t.columns = ["model", "k", "pretrained", "baseline", "pull", "diff", "diff_sd", "t_p", "holm"]
    print(t.round(4).to_string(index=False))
    print(f"mean over 15 settings: baseline {S[f'{ms}_base'].mean():.4f}, pull {S[f'{ms}_pull'].mean():.4f}, "
          f"difference {S[f'{ms}_diff'].mean():+.4f}; settings with pull > baseline: {(S[f'{ms}_diff'] > 0).sum()}/15")
print("\nshare answered yes (4-shot): baseline %.3f, pull %.3f"
      % (S.yes_four_shot_base.mean(), S.yes_four_shot_pull.mean()))

seeds = [s for s in range(10) if ("llama-3-8b", "ta_pull", s) in stats and ("llama-3-8b", "baseline", s) in stats]
if len(seeds) > 3:
    print(f"\nllama-3-8b, last 4 layers, {len(seeds)} seeds:")
    for ms in MEAS:
        b = np.array([stats[("llama-3-8b", "baseline", s)][ms] for s in seeds])
        p = np.array([stats[("llama-3-8b", "ta_pull", s)][ms] for s in seeds])
        print(f"  {ms}: baseline {b.mean():.4f}, pull {p.mean():.4f}, diff {(p - b).mean():+.4f} "
              f"± {(p - b).std(ddof=1):.4f}, {(p > b).sum()}/{len(seeds)} up, t-test p {ttest_rel(p, b).pvalue:.3f}")
