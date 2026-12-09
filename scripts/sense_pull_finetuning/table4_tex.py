"""Writes Table 4 (paper Section 5) as LaTeX from section5/summary.csv (section5_numbers.py output).
    python scripts/sense_pull_finetuning/table4_tex.py <section5/summary.csv> <out.tex>"""
import csv, sys
R = {(r["model"], r["setting"], r["layers"], r["condition"]): r for r in csv.DictReader(open(sys.argv[1]))}
NAMES = {"llama-3-8b": "LLaMA-3-8B", "llama-3.1-8b": "LLaMA-3.1-8B", "qwen1.5-7b": "Qwen1.5-7B",
         "qwen2-7b": "Qwen2-7B", "qwen2.5-7b": "Qwen2.5-7B"}
def sci(x):
    m, e = f"{float(x):.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"
rows = []
for m, name in NAMES.items():
    conds = [("baseline", "Ref."), ("ta_pull", "Pull")] + ([("ta_pull_shuf", "Control")] if m in ("llama-3-8b", "qwen2.5-7b") else [])
    for k, (c, lab) in enumerate(conds):
        r, mid = R[(m, "last4", "last4", c)], R[(m, "last4", "middle", c)]
        raw = float(r["sep_raw_mean"])
        rows.append(" & ".join([name if k == 0 else "", lab,
            f"{raw:.3f}" if raw > 1e-3 else sci(raw),
            f"{float(r['cross_word_mean']):.3f}" if float(r['cross_word_mean']) < 0.99 else f"{float(r['cross_word_mean']):.4f}",
            f"{float(r['other_tok_mean']):.3f}" if float(r['other_tok_mean']) < 0.99 else f"{float(r['other_tok_mean']):.4f}",
            f"{float(r['norm_mean']):.0f}", f"{float(r['q_pc3_mean']):.3f}",
            f"{float(mid['cross_word_mean']):.2f}", f"{float(mid['norm_mean']):.1f}",
            f"{float(r['pc3_ci_mean']):.3f} [{float(r['pc3_ci_lo']):.3f}, {float(r['pc3_ci_hi']):.3f}]"]) + r" \\")
    rows.append(r"\addlinespace")
rows = rows[:-1]
tex = r"""\begin{table*}[!t]
\centering
\caption{Representation geometry in the last four layers (regularised in the pull and control conditions) and in the
middle layer, which is never regularised. Values are means over three seeds and over the layers; 50 held-out words,
624 target occurrences, 2,487 other tokens. Raw Sep: Eq.~\eqref{eq:sep} without centring. $q$: mean length of the
other\_pc3-centred vectors divided by the mean length of the hidden states. Centred Sep: other\_pc3, with a 95\%
bootstrap interval over the 50 words.}
\label{tab:geometry}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llccccccc c@{}}
\toprule
 & & \multicolumn{6}{c}{Last four layers} & \multicolumn{2}{c}{Middle layer} \\
\cmidrule(lr){3-8}\cmidrule(lr){9-10}
Model & Condition & Raw Sep & Cross-word & Other-token & Norm & $q$ & & Cross-word & Norm \\
"""
# simpler, consistent column layout
tex = r"""\begin{table*}[!t]
\centering
\caption{Representation geometry in the last four layers (regularised in the pull and control conditions) and in the
middle layer, which is never regularised. Means over three seeds and over the layers; 50 held-out words, 624 target
occurrences and 2,487 other tokens. Raw Sep: Eq.~\eqref{eq:sep} without centring; cross-w.\ and other-t.: mean cosine similarity between
occurrences of different words and between other tokens; $q$: mean length of the other-token-PC3-centred vectors divided by the mean length of the hidden states;
centred Sep: other-token PC3, with a 95\% bootstrap interval over the 50 words. Ref.: reference.}
\label{tab:geometry}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{@{}llcccccccc@{}}
\toprule
 & & \multicolumn{6}{c}{Last four layers} & \multicolumn{2}{c}{Middle layer} \\
\cmidrule(lr){3-8}\cmidrule(l){9-10}
Model & Condition & Raw Sep & Cross-w. & Other-t. & Norm & $q$ & Centred Sep & Cross-w. & Norm \\
\midrule
"""
# reorder: centred Sep before the middle-layer columns
out = []
for line in rows:
    if line == r"\addlinespace":
        out.append(line); continue
    cells = line[:-3].split(" & ")
    cells = cells[:7] + [cells[9]] + cells[7:9]
    out.append(" & ".join(cells) + r" \\")
tex += "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
open(sys.argv[2], "w").write(tex)
print(tex)
