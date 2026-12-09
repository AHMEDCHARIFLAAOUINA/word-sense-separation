"""Summary of experiment 1 (linear probe on the saved adapters). Reads only
results/analysis/_finetune/linear_probe/*.csv and writes
results/analysis/_finetune/linear_probe_summary.csv (+ prints the table).

For each model and layer setting (last 4 / 8 / 10 blocks), the probe accuracy and the cosine
separation are averaged over the 50 held-out words and over the layers of that setting, for the
pretrained model, the 3 reference runs and the 3 pull runs of the same seeds. Seed-paired
difference pull - reference with a paired t-test; chance = mean majority-sense share.
    python scripts/sense_pull_finetuning/summarise_linear_probe.py
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[2] if len(sys.argv) < 2 else Path(sys.argv[1])
IN = ROOT / "results/analysis/_finetune/linear_probe"
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
NL = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
K = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}

D = pd.concat([pd.read_csv(f) for f in glob.glob(str(IN / "*.csv"))], ignore_index=True)
print(f"{D.run.nunique()} runs, {D.word.nunique()} words; rows without a score: {D.accuracy.isna().sum()}")
D["majority"] = 1 - D.n_minority / D.n


def kind_seed(run):
    m = re.match(r"final_gsm8k_full_.+?_(baseline|ta_pull(?:_last\d+)?)_s(\d+)$", run)
    return (m.group(1), int(m.group(2))) if m else ("pretrained", -1)


KS = {r: kind_seed(r) for r in D.run.unique()}   # once per run, not per row
D["kind"] = D.run.map(lambda r: KS[r][0])
D["seed"] = D.run.map(lambda r: KS[r][1])


def avg(model, kind, seed, layers):
    d = D[(D.model == model) & (D.kind == kind) & (D.seed == seed) & (D.layer.isin(layers))]
    w = d.groupby("word")[["accuracy", "cos_sep", "majority"]].mean()   # mean over layers, per word
    return w.accuracy.mean(), w.cos_sep.mean(), w.majority.mean(), len(w)


rows = []
for m in MODELS:
    L = NL[m]
    mid = [L // 2]
    for kind, k in K.items():
        layers = list(range(L - k + 1, L + 1))
        pre = avg(m, "pretrained", -1, layers)
        b = [avg(m, "baseline", s, layers) for s in range(3)]
        p = [avg(m, kind, s, layers) for s in range(3)]
        bm = [avg(m, "baseline", s, mid)[0] for s in range(3)]
        pm = [avg(m, kind, s, mid)[0] for s in range(3)]
        ba, pa = np.array([x[0] for x in b]), np.array([x[0] for x in p])
        rows.append(dict(model=m, k=k, words=p[0][3], chance=round(pre[2], 3),
                         acc_pretrained=pre[0], acc_baseline=ba.mean(), acc_pull=pa.mean(),
                         acc_diff=(pa - ba).mean(), acc_diff_sd=(pa - ba).std(ddof=1),
                         t_p=ttest_rel(pa, ba).pvalue,
                         sep_baseline=np.mean([x[1] for x in b]), sep_pull=np.mean([x[1] for x in p]),
                         mid_acc_baseline=np.mean(bm), mid_acc_pull=np.mean(pm)))
S = pd.DataFrame(rows)
S.to_csv(IN.parent / "linear_probe_summary.csv", index=False)
pd.set_option("display.width", 220)
print(S.round(4).to_string(index=False))
print("\nmean over the 15 settings: accuracy baseline %.3f, pull %.3f, difference %+.3f; "
      "cosine separation baseline %.4f, pull %.6f"
      % (S.acc_baseline.mean(), S.acc_pull.mean(), S.acc_diff.mean(), S.sep_baseline.mean(), S.sep_pull.mean()))