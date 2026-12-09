"""Section 6 tables and Figure 3, parsed from section6_numbers.py's report.txt (no recomputation, so the paper shows
exactly the numbers of that report).
    python scripts/sense_pull_finetuning/section6_tables.py <section6/report.txt> <out_dir>
Writes table_summary.tex (Table 5), table_wic_gsm8k.tex (Appendix B), table_benchmarks.tex (Appendix B),
fig3_probe.pdf."""
import re
import sys
from pathlib import Path

import numpy as np

rep, out = Path(sys.argv[1]).read_text(), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
NAMES = {"llama-3-8b": "LLaMA-3-8B", "llama-3.1-8b": "LLaMA-3.1-8B", "qwen1.5-7b": "Qwen1.5-7B",
         "qwen2-7b": "Qwen2-7B", "qwen2.5-7b": "Qwen2.5-7B"}
num = r"([+-]?\d+\.\d+)"
sec = lambda a, b: rep[rep.index(a):rep.index(b)] if b else rep[rep.index(a):]
mm = lambda x: x.replace("-", "$-$", 1) if x.startswith("-") else x


def signed(x, d):
    v = float(x)
    s = f"{v:+.{d}f}"
    return s.replace("-", "$-$") if v < 0 else s


# ---- probes (section A)
A = sec("=== A.", "=== B.")
probe = {}
for m_, k, ref, pul, d, lo, hi, p, h, dn, er, erl, erh, ep, epl, eph, md, mlo, mhi in re.findall(
        r"(\S+)\s+last(\d+)\s+ref (\S+) pull (\S+) diff (\S+) \[(\S+), (\S+)\] p (\S+) Holm (\S+) down (\d+)/50.*?"
        r"above null \(layers [^)]*\): ref (\S+) \[(\S+),(\S+)\] pull (\S+) \[(\S+),(\S+)\] \| middle layer diff "
        r"(\S+) \[(\S+), (\S+)\]", A):
    probe[(m_, int(k))] = dict(ref=float(ref), pull=float(pul), d=float(d), lo=float(lo), hi=float(hi), holm=float(h),
                              down=int(dn), er=(float(er), float(erl), float(erh)), ep=(float(ep), float(epl), float(eph)))
ctrl = {m_: (float(a), float(b), float(c)) for m_, a, b, c in
        re.findall(r"(\S+): control accuracy above null (\S+) \[(\S+), (\S+)\]", A)}
assert len(probe) == 15 and len(ctrl) == 2, (len(probe), len(ctrl))

# ---- WiC (section B): four-shot accuracy, four-shot AUROC, zero-shot AUROC
B = sec("=== B.", "=== C.")
wic = {}
for block in ("four_shot acc", "four_shot auc", "zero_shot acc", "zero_shot auc"):
    part = B[B.index(block):]
    nxt = [part.index(x) for x in ("four_shot", "zero_shot", "scored item") if x in part[10:]]
    part = part[:min(i + 10 for i in [part[10:].index(x) for x in ("four_shot", "zero_shot", "scored item")
                                       if x in part[10:]])]
    for m_, k, ref, ch, sd, p, h in re.findall(r"(\S+)\s+last(\d+)\s+ref\s+(\S+)\s+change\s+(\S+) \(SD (\S+);.*?\)\s+"
                                               r"p (\S+)\s+Holm (\S+)", part):
        wic[(block, m_, int(k))] = dict(ref=float(ref), ch=float(ch), sd=float(sd), holm=float(h))
assert len(wic) == 60, len(wic)

# ---- GSM8K (section C)
C = sec("=== C.", "=== D.")
gpre = {m_: dict(pre=float(a), ref=float(b), refsd=float(c), raw=float(d), cont=e) for m_, a, b, c, d, e in re.findall(
    r"(\S+)\s+pretrained (\S+) \(continuation [^)]*\) \| reference (\S+) \(SD (\S+); without stop rule (\S+); "
    r"continuation ([^%]*)%\)", C)}
gsm = {(m_, int(k)): dict(ch=float(ch), sd=float(sd), holm=float(h), cont=c) for m_, k, ch, sd, h, c in re.findall(
    r"(\S+)\s+last(\d+)\s+change\s+(\S+) \(SD (\S+);.*?Holm (\S+) \| continuation ([^%]*)%", C)}
assert len(gpre) == 5 and len(gsm) == 15

# ---- benchmarks (section D)
D = sec("=== D.", "=== E.")
bench = {b: (float(a), float(lo), float(hi), s, r) for b, a, lo, hi, s, r in re.findall(
    r"(\w+)\s+mean change (\S+)\s+range (\S+) to (\S+)\s+settings > 0 (\d+/15)\s+runs > 0 (\d+/45)", D)}

# ---- summary (section E)
E = sec("=== E.", "missing files")
summ = {(m_, int(k)): tuple(map(float, v)) for m_, k, *v in re.findall(
    r"(\S+)\s+last(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\n", E)}
assert len(summ) == 15

# Table 5 -------------------------------------------------------------------------------------------------
L = []
for m_, nm in NAMES.items():
    for j, k in enumerate((4, 8, 10)):
        pc3, dp, dw, dg, db = summ[(m_, k)]
        L.append(" & ".join([nm if j == 0 else "", f"last {k}", signed(pc3, 3), signed(dp, 3), signed(dw, 1),
                             signed(dg, 1), signed(db, 2)]) + r" \\")
    L.append(r"\addlinespace")
t5 = r"""\begin{table*}[!t]
\centering
\caption{Seed-paired changes (pull minus reference, mean over seeds 0--2) for every model and layer setting.
Centred Sep: other-token PC3 separation in the regularised layers (Section~\ref{sec:geometry}); probe: linear-probe
accuracy (fraction) in the regularised layers; WiC: 4-shot accuracy (points); GSM8K: stop-rule accuracy (points);
benchmarks: equally weighted mean over the eleven benchmarks (points). The columns are different measurements on
different scales and are not comparable in magnitude. Significance is given in the text, not in this table.}
\label{tab:summary}
\footnotesize
\begin{tabular}{@{}llccccc@{}}
\toprule
Model & Setting & Centred Sep & Probe & WiC 4-shot & GSM8K & Bench. \\
\midrule
""" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(out / "table_summary.tex").write_text(t5)

# Appendix: WiC and GSM8K per setting (two tables) -----------------------------------------------------------
LW, LG = [], []
for m_, nm in NAMES.items():
    g = gpre[m_]
    for j, k in enumerate((4, 8, 10)):
        w4, a4, a0, gg = (wic[("four_shot acc", m_, k)], wic[("four_shot auc", m_, k)], wic[("zero_shot auc", m_, k)],
                          gsm[(m_, k)])
        LW.append(" & ".join([nm if j == 0 else "", f"last {k}", f"{w4['ref']:.1f}" if j == 0 else "",
                              f"{signed(w4['ch'], 1)} ({w4['sd']:.1f})", signed(a4["ch"], 1),
                              signed(a0["ch"], 1) + ("$^{*}$" if a0["holm"] < 0.05 else "")]) + r" \\")
        LG.append(" & ".join([nm if j == 0 else "", f"last {k}", (f"{g['pre']:.1f} / {g['ref']:.1f}" if j == 0 else ""),
                              f"{signed(gg['ch'], 1)} ({gg['sd']:.1f})", gg["cont"].replace(" / ", "/")]) + r" \\")
    LW.append(r"\addlinespace")
    LG.append(r"\addlinespace")
tb = r"""\begin{table*}[!t]
\centering
\caption{WiC per model and layer setting: reference 4-shot accuracy (\%), and pull minus reference (points; mean
(SD) over three seeds) for 4-shot accuracy, 4-shot AUROC and zero-shot AUROC of the yes--no margin. $^{*}$ Holm-adjusted
$p < 0.05$ over the 15 settings (the only such case).}
\label{tab:wic-gsm8k}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
Model & Setting & Ref.\ acc. & $\Delta$ acc. & $\Delta$ AUROC & $\Delta$ AUROC \\
 & & 4-shot & 4-shot & 4-shot & 0-shot \\
\midrule
""" + "\n".join(LW[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
tb += r"""
\begin{table*}[!t]
\centering
\caption{GSM8K per model and layer setting: stop-rule accuracy (\%) of the pretrained / reference model (reference:
mean of seeds 0--2), pull minus reference (points; mean (SD) over three seeds), and the share of the pull runs' outputs
(\%, seeds 0/1/2) that the stop rule cut additionally (new questions in formats other than a new line beginning
with ``\texttt{Question:}'', which is cut during generation for every run).}
\label{tab:gsm8k}
\footnotesize
\begin{tabular}{@{}llccc@{}}
\toprule
Model & Setting & Pretrained / reference & $\Delta$ accuracy & Additional cuts (\%) \\
\midrule
""" + "\n".join(LG[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(out / "table_wic_gsm8k.tex").write_text(tb)

# Appendix: benchmarks ---------------------------------------------------------------------------------------
BN = {"arc_c": "ARC-Challenge", "hellaswag": "HellaSwag", "piqa": "PIQA", "siqa": "SIQA", "csqa": "CommonsenseQA",
      "obqa": "OpenBookQA", "mmlu": "MMLU", "mmlu_math": "MMLU-math", "strategyqa": "StrategyQA",
      "tydiqa": "TyDi~QA", "theoremqa": "TheoremQA", "mean11": "Mean of 11", "mean10": "Mean of 10"}
SC = {"tydiqa": "generated", "theoremqa": "generated"}
L = []
for b, nm in BN.items():
    a, lo, hi, s, r = bench[b]
    if b == "mean11":
        L.append(r"\midrule")
    L.append(" & ".join([nm, SC.get(b, "choice" if not b.startswith("mean") else ""), signed(a, 2),
                         f"{signed(lo, 2)} to {signed(hi, 2)}", s, r]) + r" \\")
tbe = r"""\begin{table*}[!t]
\centering
\caption{Change in accuracy (points) per benchmark, pull minus reference: mean and range over the 15 model and layer
settings (each the mean of three seed-paired differences), settings and individual runs with a positive change.
Mean of 10: without TheoremQA.}
\label{tab:benchmarks}
\scriptsize
\begin{tabular}{@{}llcccc@{}}
\toprule
Benchmark & Scored by & Mean change & Range & Settings $>0$ & Runs $>0$ \\
\midrule
""" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
(out / "table_benchmarks.tex").write_text(tbe)

# Figure 3 ---------------------------------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.5, 2.6))
COL = {"Reference": "#8c8c8c", "Pull": "#0b4f9c", "Control": "#d55e00"}
off = {"Reference": -0.22, "Pull": 0.0, "Control": 0.22}
for i, m_ in enumerate(NAMES):
    pts = {"Reference": probe[(m_, 4)]["er"], "Pull": probe[(m_, 4)]["ep"]}
    if m_ in ctrl:
        pts["Control"] = ctrl[m_]
    for c, (v, lo, hi) in pts.items():
        ax.errorbar(i + off[c], v, yerr=[[v - lo], [hi - v]], fmt="o", ms=4, color=COL[c], capsize=2, lw=1,
                    label=c if i in (0,) else None)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(5))
ax.set_xticklabels([n.replace("-", "-\n", 1) for n in NAMES.values()])
ax.set_ylabel("Probe accuracy above\nshuffled-label null")
ax.set_ylim(0, 0.32)
ax.margins(x=0.06)
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.14), handletextpad=0.2, columnspacing=0.8)
fig.savefig(out / "fig3_probe.pdf")
fig.savefig(out / "fig3_probe.png", dpi=300)
print("written:", sorted(p.name for p in out.iterdir()))
