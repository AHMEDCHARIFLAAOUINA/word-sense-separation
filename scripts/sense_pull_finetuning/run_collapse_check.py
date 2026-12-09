"""Run collapse_check.py on the pretrained models, all saved GSM8K LoRA adapters and the DoRA adapters.
Skips finished runs. LoRA and DoRA runs are kept as separate files and groups.

    CUDA_VISIBLE_DEVICES=0 python scripts/sense_pull_finetuning/run_collapse_check.py --models llama-3-8b llama-3.1-8b
    CUDA_VISIBLE_DEVICES=1 python scripts/sense_pull_finetuning/run_collapse_check.py --models qwen1.5-7b qwen2-7b qwen2.5-7b --dora
    python scripts/sense_pull_finetuning/run_collapse_check.py --list      # only show what would run
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
VARIANTS = ["baseline", "ta_pull", "ta_pull_last8", "ta_pull_last10"]
OUT = ROOT / "results/analysis/_finetune/collapse_check"
LOGS = ROOT / "logs/collapse_check"


def lora_jobs(models):
    for m in models:
        yield m, "none", f"pretrained_{m}"
        seeds = range(10) if m == "llama-3-8b" else range(3)
        for v in VARIANTS:
            for s in seeds:
                name = f"final_gsm8k_full_{m}_{v}_s{s}"
                if (ROOT / "adapters" / name).is_dir():
                    yield m, f"adapters/{name}", name


def dora_jobs(models):
    """Every saved adapter whose config says use_dora=true; the model is found from its base path."""
    from src.models.hf_loader import MODEL_PATHS
    by_path = {str(Path(p).resolve()): m for m, p in MODEL_PATHS.items()}
    for cfg in sorted((ROOT / "adapters").glob("*/adapter_config.json")):
        c = json.load(open(cfg))
        if not c.get("use_dora"):
            continue
        m = by_path.get(str(Path(str(c.get("base_model_name_or_path"))).resolve()))
        if m is None:
            print(f"skip {cfg.parent.name}: base model {c.get('base_model_name_or_path')} not recognised", flush=True)
            continue
        if m in models:
            yield m, f"adapters/{cfg.parent.name}", cfg.parent.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--dora", action="store_true", help="also run the DoRA adapters of these models")
    ap.add_argument("--list", action="store_true", help="print the runs and stop")
    a = ap.parse_args()
    jobs = list(lora_jobs(a.models)) + (list(dora_jobs(a.models)) if a.dora else [])
    todo = [j for j in jobs if not (OUT / f"{j[2]}.json").exists()]
    print(f"{len(jobs)} runs, {len(todo)} to do", flush=True)
    if a.list:
        for m, adapter, name in jobs:
            print(f"  {m:13s} {name}{'' if (OUT / f'{name}.json').exists() else '   (to do)'}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    for k, (m, adapter, name) in enumerate(todo, 1):
        with open(LOGS / f"{name}.log", "w") as log:
            r = subprocess.run(["python", "scripts/sense_pull_finetuning/collapse_check.py",
                                "--model", m, "--adapter", adapter],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"[{k}/{len(todo)}] {name}: {'ok' if r.returncode == 0 else 'FAILED, see ' + str(LOGS / (name + '.log'))}",
              flush=True)


if __name__ == "__main__":
    main()
