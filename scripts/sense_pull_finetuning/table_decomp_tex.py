"""Appendix table of the decomposition (Eq. 5) from decomposition/per_run.csv (decompose_sep.py output):
one row per model x layer setting, seed means (min-max over the three seeds for the rho^2 share).
    python scripts/sense_pull_finetuning/table_decomp_tex.py <decomposition/per_run.csv> <out.tex>"""
import csv, sys
import numpy as np
R = [r for r in csv.DictReader(open(sys.argv[1])) if r["group"] in ("main45", "control", "dora")]
NAMES = {"llama-3-8b": "LLaMA-3-8B", "llama-3.1-8b": "LLaMA-3.1-8B", "qwen1.5-7b": "Qwen1.5-7B",
         "qwen2-7b": "Qwen2-7B", "qwen2.5-7b": "Qwen2.5-7B"}
f = lambda rows, q: np.mean([float(r[q]) for r in rows])
lines = []
for g, glab in (("main45", None), ("control", "Control"), ("dora", "DoRA")):
    if g != "main45":
        lines.append(r"\midrule")
    for m, name in NAMES.items():
        for st in ("last4", "last8", "last10"):
            H = [r for r in R if r["group"] == g and r["model"] == m and r["setting"] == st]
            if not H:
                continue
            sr = [float(r["share_r"]) for r in H]
            lines.append(" & ".join([
                name + (f" ({glab})" if glab else ""), st.replace("last", "last "),
                f"{f(H,'r_ref'):.3f}", f"${f(H,'r_int')*1e4:.1f}$",
                f"{f(H,'C_ref'):.3f}", f"{f(H,'C_int'):.3f}",
                f"{f(H,'kappa_ref'):.2f}", f"{f(H,'kappa_int'):.2f}",
                f"{f(H,'log_total'):.2f}",
                f"{f(H,'share_r'):.2f} ({min(sr):.2f}--{max(sr):.2f})",
                f"{f(H,'share_C'):.2f}", (lambda v: f"{0.0 if abs(v) < 0.005 else v:+.2f}")(f(H,"share_kappa"))]) + r" \\")
tex = r"""\begin{table*}[!t]
\centering
\caption{Decomposition of the decline in raw separation (Eq.~\eqref{eq:logdecomp}) for every model and layer setting:
means over the three seed-paired runs (range over seeds for the $\bar r$ share). Units are the 50 words $\times$ the
regularised layers. $\bar r_{\mathrm{int}}$ is given in units of $10^{-4}$. Shares are fractions of the observed
$\log(\bar S_{\mathrm{ref}}/\bar S_{\mathrm{int}})$; they describe the decomposition, not causes. The log identity is
defined (all quantities positive) in all 54 runs (45 pull, 6 control, 3 DoRA); reconstruction errors are below $10^{-14}$.}
\label{tab:decomposition}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}llcccccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{$\bar r$} & \multicolumn{2}{c}{$\bar C$} & \multicolumn{2}{c}{$\kappa$} & & \multicolumn{3}{c}{Share of the log reduction} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){10-12}
Model & Setting & ref & int & ref & int & ref & int & $\log\frac{\bar S_{\mathrm{ref}}}{\bar S_{\mathrm{int}}}$ & $\bar r$ & $\bar C$ & $\kappa$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
open(sys.argv[2], "w").write(tex)
print(tex)
