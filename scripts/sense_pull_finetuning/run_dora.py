"""Comparison with another fine-tuning method (TA, 2 Dec): DoRA instead of LoRA, same setting as the main study.
Design fixed before running: qwen2.5-7b, last 4 layers (25-28), DoRA (use_dora=True, otherwise the same LoRA
settings), dora_baseline (lambda 0) vs dora_ta_pull (pull loss, lambda 1, span mean), seeds 0-2 = 6 runs.
Then GSM8K official-test evaluation (eval_final.py, final_eval_v2) and the 11 benchmarks (eval_broad.py).
Skips finished jobs (resumable). Run:  python scripts/sense_pull_finetuning/run_dora.py"""
import subprocess, time, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
M, LAYERS = "qwen2.5-7b", "25-28"
SEEDS = (0, 1, 2)
VARIANTS = {"dora_baseline": ["--baseline"], "dora_ta_pull": ["--loss", "ta_pull", "--span", "mean"]}


def train_job(v, s):
    tag = f"{M}_{v}"
    cmd = ["python", "-m", "src.finetune.sense_pull_regulariser_dora", "--model", M, "--task", "gsm8k_full",
           "--seed", str(s), "--layers", LAYERS, "--tag", tag,
           "--save-adapter", f"adapters/final_gsm8k_full_{tag}_s{s}"] + VARIANTS[v]
    return f"final_gsm8k_full_{tag}_s{s}", cmd, "saved ->"


def gsm_job(v, s):
    cmd = ["python", "scripts/sense_pull_finetuning/eval_final.py", "--eval", "gsm8k_full", "--model", M,
           "--adapter", f"adapters/final_gsm8k_full_{M}_{v}_s{s}", "--seed", str(s), "--out-dir", "final_eval_v2"]
    return f"v2eval_gsm8k_full__final_gsm8k_full_{M}_{v}_s{s}", cmd, "stop-rule accuracy"


def broad_job(v, s):
    a = f"adapters/final_gsm8k_full_{M}_{v}_s{s}"
    return f"broadfull_{Path(a).name}", ["python", "scripts/sense_pull_finetuning/eval_broad.py", "--model", M, "--adapter", a], "ALL DONE"


def log(name):
    return ROOT / "logs" / f"{name}.log"


def done(name, marker):
    p = log(name)
    return p.exists() and marker in p.read_text(errors="ignore")


def free_gpus(busy):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [int(i) for i, mem in (l.split(",") for l in out.strip().splitlines())
            if int(mem) < 2000 and int(i) not in busy]


def run_queue(jobs, title):
    todo = [j for j in jobs if not done(j[0], j[2])]
    print(f"{title}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    running, failed = {}, 0
    while todo or running:
        for g, (j, p) in list(running.items()):
            if p.poll() is not None:
                ok = done(j[0], j[2])
                failed += not ok
                print(f"{time.strftime('%H:%M')} {'done' if ok else 'FAILED'} {j[0]}", flush=True)
                del running[g]
        for g in free_gpus(running)[:max(0, 7 - len(running))]:
            if not todo:
                break
            j = todo.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
            running[g] = (j, subprocess.Popen(j[1], cwd=ROOT, env=env, stdout=open(log(j[0]), "w"),
                                              stderr=subprocess.STDOUT))
            print(f"{time.strftime('%H:%M')} start {j[0]} on GPU {g}", flush=True)
            time.sleep(20)
        time.sleep(30)
    return failed


f1 = run_queue([train_job(v, s) for v in VARIANTS for s in SEEDS], "PHASE 1 training (DoRA)")
f2 = run_queue([gsm_job(v, s) for v in VARIANTS for s in SEEDS], "PHASE 2 GSM8K official test")
f3 = run_queue([broad_job(v, s) for v in VARIANTS for s in SEEDS], "PHASE 3 eleven benchmarks")
print(f"all done (FAILED: training {f1}, gsm8k {f2}, broad {f3})", flush=True)
