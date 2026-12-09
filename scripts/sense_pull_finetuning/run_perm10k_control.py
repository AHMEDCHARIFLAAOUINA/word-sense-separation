"""Control runs (sense labels shuffled within each word; last 4 layers; seeds 0-2): rerun collapse_validate.py with
10,000 permutations, the same protocol as run_perm10k.py for the 45 pull runs. Writes to the same separate folder
(collapse_validate_perm10k); the 1,000-permutation results are untouched.
Uses the reference estimates saved by the main validation run (shared-reference centring is recomputed too).

    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/run_perm10k_control.py --models llama-3-8b
    python scripts/sense_pull_finetuning/run_perm10k_control.py --list
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["llama-3-8b", "qwen2.5-7b"]
PULL = ["ta_pull_shuf"]
REF_DIR = ROOT / "results/analysis/_finetune/collapse_validate"
OUT = ROOT / "results/analysis/_finetune/collapse_validate_perm10k"
LOGS = ROOT / "logs/collapse_validate_perm10k"


def jobs(models):
    for m in models:
        for v in PULL:
            for s in range(3):
                n = f"final_gsm8k_full_{m}_{v}_s{s}"
                yield m, n, REF_DIR / f"final_gsm8k_full_{m}_baseline_s{s}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    js = list(jobs(a.models))
    todo = [j for j in js if not (OUT / f"{j[1]}.json").exists()]
    print(f"{len(js)} runs, {len(todo)} to do", flush=True)
    if a.list:
        for m, n, ref in js:
            ok = "adapter ok" if (ROOT / "adapters" / n).is_dir() else "ADAPTER MISSING"
            rk = "ref ok" if ref.exists() else "REF ESTIMATES MISSING"
            print(f"  {m:13s} {n}  [{ok}, {rk}]")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    for k, (m, n, ref) in enumerate(todo, 1):
        cmd = ["python", "scripts/sense_pull_finetuning/collapse_validate.py", "--model", m,
               "--adapter", f"adapters/{n}", "--n-perm", "10000", "--out-dir", str(OUT), "--ref-estimates", str(ref)]
        with open(LOGS / f"{n}.log", "w") as log:
            r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"[{k}/{len(todo)}] {n}: {'ok' if r.returncode == 0 else 'FAILED, see ' + str(LOGS / (n + '.log'))}",
              flush=True)


if __name__ == "__main__":
    main()
