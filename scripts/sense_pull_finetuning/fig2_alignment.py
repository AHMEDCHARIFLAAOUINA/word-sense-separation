"""Figure 2 of the paper (cross-word and other-token cosine across layers; reference / pull / control).
    python scripts/sense_pull_finetuning/fig2_alignment.py   -> results/figures/neurocomputing/fig2_alignment.pdf"""
import pathlib
import matplotlib
matplotlib.use("Agg")


def apply_figure_style(sizes=(9, 8, 7)):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": sizes[0], "axes.labelsize": sizes[0], "axes.titlesize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42})


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", va="bottom")


import json, numpy as np, matplotlib.pyplot as plt
from PIL import Image
D = pathlib.Path(__file__).resolve().parents[2] / "results/analysis/_finetune/collapse_validate"
MODELS = {"llama-3-8b": ("LLaMA-3-8B", 32), "qwen2.5-7b": ("Qwen2.5-7B", 28)}
CONDS = [("baseline", "Reference", "#8c8c8c"), ("ta_pull_shuf", "Control (shuffled labels)", "#d55e00"),
         ("ta_pull", "Pull (sense-conditioned)", "#0b4f9c")]
METRICS = [("cross_word", "Cross-word cosine"), ("other_tok", "Other-token cosine")]

apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
data_log = {}
for j, (m, (mname, n)) in enumerate(MODELS.items()):
    layers = [n // 2] + list(range(n - 9, n + 1))
    xpos = [0] + list(range(2, 12))          # gap between middle layer and the last ten
    for i, (q, qlab) in enumerate(METRICS):
        ax = axes[i, j]
        ax.axvspan(xpos[-4] - 0.5, xpos[-1] + 0.5, color="#000000", alpha=0.06, lw=0)   # regularised (last 4)
        for c, lab, col in CONDS:
            runs = []
            for s in range(3):
                d = json.load(open(D / f"final_gsm8k_full_{m}_{c}_s{s}.json"))["layers"]
                runs.append([d[str(l)][q] for l in layers])
            runs = np.array(runs)
            data_log[(m, q, c)] = runs
            for r in runs:
                ax.plot(xpos[1:], r[1:], color=col, lw=0.6, alpha=0.35, zorder=2)
                ax.plot(xpos[:1], r[:1], "o", color=col, ms=2, alpha=0.35, zorder=2)
            mu = runs.mean(0)
            ax.plot(xpos[:1], mu[:1], "o", color=col, ms=4, zorder=3)
            ax.plot(xpos[1:], mu[1:], "-o", color=col, ms=3.5, lw=1.4, zorder=3, label=lab)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{layers[0]}\n(mid)"] + [str(l) for l in layers[1:]])
        ax.set_xlim(-0.6, 11.6)
        ax.set_ylim(0, 1.05)
        ax.plot([0.85, 1.15], [-0.04, 0.04], color="k", lw=0.8, transform=ax.get_xaxis_transform(), clip_on=False)
        if j == 0:
            ax.set_ylabel(qlab)
        if i == 1:
            ax.set_xlabel("Layer")
        if i == 0:
            ax.set_title(mname)
        panel_letter(ax, "abcd"[i * 2 + j])
axes[0, 0].text(xpos[-4] - 0.35, 0.62, "regularised\n(last 4)", fontsize=7, color="#555555", va="bottom")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.95))

out = pathlib.Path(__file__).resolve().parents[2] / "results/figures/neurocomputing"; out.mkdir(exist_ok=True)
fig.savefig(out / "fig2_alignment.pdf")
print("->", out / "fig2_alignment.pdf")
