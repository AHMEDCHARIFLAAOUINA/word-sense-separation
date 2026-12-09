"""Summarise the collapse check.

LoRA: one row per model x layer setting x layer group, seed-paired with the reference runs (seeds 0-2).
DoRA: one row per DoRA adapter (pairing is done once the run names are known).
Metrics are averaged over the regularised layers of the setting (last 4, 8 or 10), or taken at the middle
(unregularised) layer; reference runs and pretrained models are measured on the same layers.

    python scripts/sense_pull_finetuning/summarise_collapse_check.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/analysis/_finetune/collapse_check"
N_LAYERS = {"llama-3-8b": 32, "llama-3.1-8b": 32, "qwen1.5-7b": 32, "qwen2-7b": 28, "qwen2.5-7b": 28}
SETTINGS = {"ta_pull": 4, "ta_pull_last8": 8, "ta_pull_last10": 10}
ALIGN = ["same_word", "same_sense", "diff_sense", "cross_word", "other_tok", "norm", "pc1"]
CENTRING = ["raw", "global", "word", "other_mean", "other_pc1", "other_pc3", "other_pc5"]


def load(name):
    p = D / f"{name}.json"
    return json.load(open(p)) if p.exists() else None


def avg(r, layers):
    """Flat dict of metrics averaged over the given layers."""
    L = r["layers"]
    out = {k: float(np.mean([L[str(l)][k] for l in layers])) for k in ALIGN}
    for c in CENTRING:
        out[f"sep_{c}"] = float(np.mean([L[str(l)]["sep"][c] for l in layers]))
        out[f"null_{c}"] = float(np.mean([L[str(l)]["sep_null_mean"][c] for l in layers]))
        out[f"resid_{c}"] = float(np.mean([L[str(l)]["residual_ratio"][c] for l in layers]))
    return out


def main():
    rows = []
    for m, L in N_LAYERS.items():
        for v, k in SETTINGS.items():
            for part, lay in (("regularised", list(range(L - k + 1, L + 1))), ("middle", [L // 2])):
                pre = load(f"pretrained_{m}")
                pairs = [(load(f"final_gsm8k_full_{m}_baseline_s{s}"), load(f"final_gsm8k_full_{m}_{v}_s{s}"))
                         for s in range(3)]
                pairs = [(avg(a, lay), avg(b, lay)) for a, b in pairs if a and b]
                if not pairs:
                    continue
                row = {"method": "lora", "model": m, "setting": f"last{k}", "layers": part, "n_seeds": len(pairs)}
                pre_avg = avg(pre, lay) if pre else None
                for key in pairs[0][0]:
                    row[f"pre_{key}"] = round(pre_avg[key], 6) if pre_avg else ""
                    row[f"ref_{key}"] = round(float(np.mean([a[key] for a, _ in pairs])), 6)
                    row[f"pull_{key}"] = round(float(np.mean([b[key] for _, b in pairs])), 6)
                rows.append(row)
    for p in sorted(D.glob("*.json")):
        r = json.load(open(p))
        if not (r.get("adapter_config") or {}).get("use_dora"):
            continue
        L = N_LAYERS[r["model"]]
        for part, lay in (("last4", list(range(L - 3, L + 1))), ("middle", [L // 2])):
            a = avg(r, lay)
            rows.append({"method": "dora", "model": r["model"], "setting": r["name"], "layers": part,
                         "n_seeds": 1, **{f"run_{k}": round(v, 6) for k, v in a.items()}})

    out = ROOT / "results/analysis/_finetune/collapse_check_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        fields += [f for f in r if f not in fields]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}\n")
    print(f"{'model':13s} {'set':6s} {'layers':11s} | same_word  | cross_word | other_tok  | "
          f"sep raw          | sep word (null)          | sep other_pc3 (null)")
    for r in rows:
        if r["method"] != "lora":
            continue
        print(f"{r['model']:13s} {r['setting']:6s} {r['layers']:11s} | "
              f"{r['ref_same_word']:.3f}>{r['pull_same_word']:.3f} | {r['ref_cross_word']:.3f}>{r['pull_cross_word']:.3f} | "
              f"{r['ref_other_tok']:.3f}>{r['pull_other_tok']:.3f} | "
              f"{r['ref_sep_raw']:.4f}>{r['pull_sep_raw']:.5f} | "
              f"{r['ref_sep_word']:.3f}>{r['pull_sep_word']:.3f} ({r['pull_null_word']:+.3f}) | "
              f"{r['ref_sep_other_pc3']:.3f}>{r['pull_sep_other_pc3']:.3f} ({r['pull_null_other_pc3']:+.3f})")


if __name__ == "__main__":
    main()
