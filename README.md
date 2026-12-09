# Widespread Directional Alignment and Partial Word-Sense Recoverability in Fine-Tuned Large Language Models

Code, dataset and result tables for the manuscript

> Ahmed Charif Laaouina, Shuoran Jiang and Qingcai Chen.
> *Widespread Directional Alignment and Partial Word-Sense Recoverability in Fine-Tuned Large Language Models.*
> Manuscript in preparation for Neurocomputing.

Five decoder LLMs are fine-tuned on GSM8K with LoRA, with and without an auxiliary objective that aligns the
hidden states of different senses of the same word (the *pull* objective), and compared with seed-matched
reference runs; a control with sense labels shuffled within each word is trained for two models, and a DoRA
variant for one. The repository contains the training code, the geometry, probe and downstream evaluations, and
the scripts that produce every number, table and figure of the paper from the saved results.

An earlier version of this repository accompanied a JAIR submission (*Downstream Effects of Controlling
Word-Sense Separation in Large Language Models*); the code for the layer-wise separation and weight-geometry
analyses of that version is kept unchanged (`run.py`, `src/analysis/`, `scripts/geometry_separation/`,
`scripts/openhownet_comparison/`) but is not used by the Neurocomputing manuscript.

## Contents

| Path | Content |
|---|---|
| `data/raw/semcor_words/` | the dataset: one JSON file per word (sentences, WordNet sense labels) and `_manifest.json` |
| `configs/words/` | one configuration file per word |
| `run.py`, `src/` | the pipeline: hidden-state extraction, separation measure, weight geometry, analysis, fine-tuning |
| `scripts/dataset/` | building and checking the dataset from SemCor 3.0 |
| `scripts/geometry_separation/` | Section 4 of the paper: batch runs, spectral truncation, robustness, tables and figures |
| `scripts/openhownet_comparison/` | Section 4.1: comparison with the OpenHowNet-based measure (run from the OpenHowNet project folder, not included) |
| `scripts/sense_pull_finetuning/` | the fine-tuning runs, the control and DoRA runs, all evaluations, and the scripts that produce the numbers, tables and figures of the Neurocomputing paper (see below) |
| `results/tables/` | result tables as CSV files; `results/tables/neurocomputing/` holds the summaries behind Sections 5–6 of the Neurocomputing paper |
| `results/figures/` | figures (PDF); `results/figures/neurocomputing/` holds Figures 2 and 3 |
| `environment/` | conda environments: `llm_env` (all models except qwen-7b), `qwen7_env` (qwen-7b), `opencompass` (benchmarks) |

The raw per-run outputs (geometry results for 97 runs, probe scores, WiC and GSM8K predictions, benchmark
predictions, and the 10,000-permutation results) are not included in this repository because of their size; they
are available from the authors on request. This repository contains the code and the processed outputs behind
every number of the paper (`results/tables/neurocomputing/`). Scripts read the raw outputs from
`results/analysis/_finetune/`.

## The dataset

SemCor 3.0; 1,000 ambiguous words; the two most frequent WordNet senses of each word; balanced classes;
one surface form per word; 16,046 sentences, each prefixed `"Example sentence: "`. The word *example*
has no results because it also appears in the prefix; the analyses therefore use 999 words. The
fine-tuning experiments hold out 50 words as a fixed probe and train on the other 949.

## Setup

```bash
conda env create -f environment/llm_env.yml        # transformers 5.4.0, peft 0.20.0, torch 2.7.1
conda activate llm_env
```

Paths are set with environment variables (defaults in brackets):

| Variable | Meaning |
|---|---|
| `WSS_MODELS` [`models`] | folder with the pretrained models (e.g. `Llama/Llama-3-8b`) |
| `WSS_BENCH_DATA` [`benchmark_data`] | folder with the benchmark data used for GSM8K and the eleven benchmarks |
| `WSS_PIPELINE` [`.`] | root of this repository (contains `data/raw/semcor_words`) |

Models are not included; they are available from their original providers on Hugging Face.

## Reproducing the Neurocomputing paper

All commands are run from the repository root. Training and evaluation need GPUs (8x V100 32 GB were used);
the analysis scripts (last block) need only the saved results and run on a CPU.

| Paper | What | Command / script |
|---|---|---|
| §4.2–4.3 | pull runs, 5 models x last 4/8/10 layers x seeds 0–2 (+ LLaMA-3-8B seeds 3–9) and references (`--baseline`) | `scripts/sense_pull_finetuning/run_llama_full.py`, `run_qwen_full.py`, `run_pull_layers.py`, `run_llama_10seeds.py` (training code: `src/finetune/sense_pull_regulariser.py`, `--loss ta_pull --span mean`) |
| §4.2 | DoRA variant (Qwen2.5-7B, last 4 layers, seeds 0–2) | `scripts/sense_pull_finetuning/run_dora.py` (`src/finetune/sense_pull_regulariser_dora.py`: identical except `use_dora=True`) |
| §4.4 | label-shuffled control (LLaMA-3-8B, Qwen2.5-7B, last 4 layers, seeds 0–2) | `scripts/sense_pull_finetuning/run_control.py` (`src/finetune/sense_pull_control.py`) |
| §4.5 | GSM8K (stop rule), eleven benchmarks, WiC | `eval_final.py --eval gsm8k_full --out-dir final_eval_v2`, `run_broad_full.py` / `eval_broad.py`, `eval_wic_adapters.py` |
| §5 | geometry of every run (1,000 permutations), float32 subset | `run_collapse_validate.py` (`collapse_validate.py`), summary `summarise_collapse_validate.py` |
| §5.2 | 10,000-permutation tests (45 pull tests; 6 control tests) | `run_perm10k.py` + `summarise_perm10k.py`; `run_perm10k_control.py` + `summarise_perm10k_control.py` |
| §6.1 | linear probes and empirical null | `probe_features.py`, `linear_probe_adapters.py`, `probe_validate_stats.py` |
| §4.1 | checks of the evaluation sets (identity and balance for all tokenizers) | `check_eval_sets.py`, `check_probe_truncation.py`, `wic_overlap_check.py` |
| **Analysis (CPU only)** | | |
| §5, Table 3 | all Section 5 numbers | `section5_numbers.py` then `table4_tex.py results/analysis/_finetune/section5/summary.csv table_geometry.tex` |
| §5.3, Table B.1 | decomposition (Eqs. 4–5) | `decompose_sep.py` then `table_decomp_tex.py results/analysis/_finetune/decomposition/per_run.csv table_decomposition.tex` |
| Fig. 2 | alignment across layers | `fig2_alignment.py` |
| §6.4 | 11- and 10-benchmark means | `aggregate_broad.py` |
| §6, Table 5, Tables B.2–B.4, Fig. 3 | all Section 6 numbers | `section6_numbers.py` then `section6_tables.py results/analysis/_finetune/section6/report.txt <out_dir>` |
| §7.3 | sensitivity: 47 words without good/lost/board; WiC overlap with the objective's words | `sensitivity_10dec.py` |
| §7.3 | which occurrence carries the SemCor tag when the target word occurs twice | `check_repeated_targets.py` (needs nltk) |

The outputs of the analysis scripts used for the paper are in `results/tables/neurocomputing/`; re-running the
scripts on the raw per-run outputs reproduces them byte for byte (checked for Sections 5 and 6).

The pull loss is selected with `--loss ta_pull`; `ta_pull` is its internal name and appears in the names of the
result files, and `ta_pull_shuf` marks the control runs. Other loss variants in the code (`--loss ta`,
`pushpull`) belong to earlier experiments and are not used in the paper. All training settings are listed in
Appendix A of the paper (LoRA rank 16, alpha 32, dropout 0.05, AdamW 1e-4 constant, lambda = 1, 1,991 steps).

## Licence

Code: MIT (`LICENSE`). Dataset and results: CC BY 4.0, with the SemCor/WordNet notice (`DATA_LICENSE.md`).

## Citation

```bibtex
@article{laaouina2026alignment,
  title   = {Widespread Directional Alignment and Partial Word-Sense Recoverability in Fine-Tuned Large Language Models},
  author  = {Laaouina, Ahmed Charif and Jiang, Shuoran and Chen, Qingcai},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Submitted}
}
```
