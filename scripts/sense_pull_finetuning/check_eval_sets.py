"""Checks the two evaluation sets for every model's tokenizer (tokenizers only, no model is loaded):
  - geometry set (FixedSenseProbe, seed 12345): same (word, sentence, label) list for all models? balanced per word?
  - probe set (linear_probe_adapters: all sentences of the 50 words whose target is found within MAX_LEN):
    size per model, and balance of the two senses per word AFTER the tokenizer-specific target matching.
Also reports balance of the underlying annotated examples (before any tokenizer filter).

    cd <repository root>; export PYTHONNOUSERSITE=1; \
    python scripts/sense_pull_finetuning/check_eval_sets.py"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoTokenizer                                    # noqa: E402
from src.models.hf_loader import MODEL_PATHS                              # noqa: E402
from src.finetune.sense_probe import FixedSenseProbe                      # noqa: E402
import linear_probe_adapters as lp                                        # noqa: E402

MODELS = ["llama-3-8b", "llama-3.1-8b", "qwen1.5-7b", "qwen2-7b", "qwen2.5-7b"]
EXPECTED_GEOMETRY, EXPECTED_PROBE = 624, 740                        # sizes reported in the paper
lines, geo_lists, probe_lists, FAIL = [], {}, {}, []
for m in MODELS:
    tok = AutoTokenizer.from_pretrained(MODEL_PATHS[m], trust_remote_code=True)
    p = FixedSenseProbe(tok, "cpu")
    geo_lists[m] = [(w, x["sentence"], x["label"]) for w, b in zip(p.words, p.batches) for x in b]
    g_bal = sum(len(Counter(x["label"] for x in b)) == 2 and len(set(Counter(x["label"] for x in b).values())) == 1
                for b in p.batches)                                  # exactly two senses, equal counts
    n_probe, unbal, raw_unbal = 0, [], 0
    for w in p.words:
        d = json.load(open(lp.WORD_DIR / f"{w}.json"))
        raw = Counter(d["labels"])
        raw_unbal += len(raw) != 2 or len(set(raw.values())) != 1
        idx = [lp.find_target_token_index(tok, s, d["target_word"], lp.MAX_LEN) for s in d["sentences"]]
        keep = [i for i, (t, ok) in enumerate(idx) if t is not None and ok and t < lp.MAX_LEN]
        probe_lists.setdefault(m, []).extend((w, d["sentences"][i], d["labels"][i]) for i in keep)
        c = Counter(d["labels"][i] for i in keep)
        n_probe += len(keep)
        if len(c) != 2 or len(set(c.values())) != 1:
            unbal.append((w, dict(c)))
    if g_bal != len(p.batches) or len(p.words) != 50:
        FAIL.append(f"{m}: geometry set not 50 balanced words")
    if len(geo_lists[m]) != EXPECTED_GEOMETRY or n_probe != EXPECTED_PROBE:
        FAIL.append(f"{m}: sizes {len(geo_lists[m])}/{n_probe}, expected {EXPECTED_GEOMETRY}/{EXPECTED_PROBE}")
    if unbal or raw_unbal:
        FAIL.append(f"{m}: probe set unbalanced ({len(unbal)} words after filtering, {raw_unbal} annotated)")
    lines.append(f"{m:13s} geometry: {len(p.words)} words, {len(geo_lists[m])} sentences, balanced words "
                 f"{g_bal}/{len(p.batches)} | probe: {n_probe} sentences, unbalanced words after filtering "
                 f"{len(unbal)} {unbal[:5]} | annotated data unbalanced words {raw_unbal}")
ref = geo_lists[MODELS[0]]
lines.append("geometry set identical (word, sentence, label, order) for all models: "
             + str(all(geo_lists[m] == ref for m in MODELS)))
if not all(geo_lists[m] == ref for m in MODELS):
    FAIL.append("geometry set differs between tokenisers")
same_probe = all(probe_lists[m] == probe_lists[MODELS[0]] for m in MODELS)
lines.append(f"probe set identical (word, sentence, label, order) for all models: {same_probe}")
if not same_probe:
    FAIL.append("probe set differs between tokenisers")
print("\n".join(lines))
if FAIL:
    sys.exit("CHECK FAILED:\n  " + "\n  ".join(FAIL))
print("ALL CHECKS PASSED")
