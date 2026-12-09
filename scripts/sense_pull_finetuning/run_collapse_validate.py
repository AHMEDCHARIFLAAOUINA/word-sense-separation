"""Run collapse_validate.py on all models and adapters (float16), and on a float32 subset. Skips finished runs.

Order within a model: pretrained, reference runs (LoRA and DoRA), then pull runs; every pull run uses the saved
estimates of the reference run with the same seed (and, for DoRA, the DoRA reference) for shared-reference centring.

    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/run_collapse_validate.py --models llama-3-8b
    CUDA_VISIBLE_DEVICES=4,5 python scripts/sense_pull_finetuning/run_collapse_validate.py --fp32     # needs 2 GPUs
    python scripts/sense_pull_finetuning/run_collapse_validate.py --list
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
PULL = ["ta_pull", "ta_pull_last8", "ta_pull_last10", "ta_pull_shuf"]
FP32 = {"llama-3-8b": 0, "qwen1.5-7b": 0}          # model: seed  (pretrained, reference and last-4 pull run)
OUT = ROOT / "results/analysis/_finetune/collapse_validate"
LOGS = ROOT / "logs/collapse_validate"


def adapter(name):
    return f"adapters/{name}" if (ROOT / "adapters" / name).is_dir() else None


def jobs_fp16(models):
    for m in models:
        seeds = range(10) if m == "llama-3-8b" else range(3)
        yield m, "none", f"pretrained_{m}", None, "float16"
        refs = [f"final_gsm8k_full_{m}_baseline_s{s}" for s in seeds]
        refs += [f"final_gsm8k_full_{m}_dora_baseline_s{s}" for s in range(3)]
        for r in refs:
            if adapter(r):
                yield m, adapter(r), r, None, "float16"
        for v in PULL + ["dora_ta_pull"]:
            for s in seeds:
                n = f"final_gsm8k_full_{m}_{v}_s{s}"
                ref = f"final_gsm8k_full_{m}_{'dora_baseline' if v.startswith('dora') else 'baseline'}_s{s}"
                if adapter(n) and adapter(ref):
                    yield m, adapter(n), n, ref, "float16"


def jobs_fp32():
    for m, s in FP32.items():
        ref = f"final_gsm8k_full_{m}_baseline_s{s}"
        yield m, "none", f"pretrained_{m}", None, "float32"
        yield m, adapter(ref), ref, None, "float32"
        yield m, adapter(f"final_gsm8k_full_{m}_ta_pull_s{s}"), f"final_gsm8k_full_{m}_ta_pull_s{s}", ref, "float32"


def out_name(name, dtype):
    return name + ("_fp32" if dtype == "float32" else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--fp32", action="store_true", help="run the float32 subset instead (needs 2 GPUs)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    jobs = list(jobs_fp32() if a.fp32 else jobs_fp16(a.models))
    todo = [j for j in jobs if not (OUT / f"{out_name(j[2], j[4])}.json").exists()]
    print(f"{len(jobs)} runs, {len(todo)} to do", flush=True)
    if a.list:
        for m, ad, n, ref, dt in jobs:
            print(f"  {m:13s} {dt:8s} {n}{'  ref=' + ref if ref else ''}"
                  f"{'' if (OUT / (out_name(n, dt) + '.json')).exists() else '   (to do)'}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    for k, (m, ad, n, ref, dt) in enumerate(todo, 1):
        cmd = ["python", "scripts/sense_pull_finetuning/collapse_validate.py", "--model", m, "--adapter", ad,
               "--dtype", dt]
        if ref:
            est = OUT / f"{out_name(ref, dt)}.npz"
            if not est.exists():
                print(f"[{k}/{len(todo)}] {n}: SKIPPED, reference estimates missing ({est.name})", flush=True)
                continue
            cmd += ["--ref-estimates", str(est)]
        with open(LOGS / f"{out_name(n, dt)}.log", "w") as log:
            r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"[{k}/{len(todo)}] {out_name(n, dt)}: "
              f"{'ok' if r.returncode == 0 else 'FAILED, see ' + str(LOGS / (out_name(n, dt) + '.log'))}", flush=True)


if __name__ == "__main__":
    main()
