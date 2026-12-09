"""Read-only check of the WiC protocol: where the 4-shot examples came from, and the vocabulary overlap
between the WiC validation target words and our SemCor words (all 1,000 and the 50 held-out probe words).

    python scripts/sense_pull_finetuning/wic_overlap_check.py
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import eval_wic_adapters as ew                     # noqa: E402  (28 Oct WiC code, unchanged)

items, shots, source = ew.load()
print(f"WiC validation items scored: {len(items)}; 4-shot examples from: {source}")
print(f"train files present in {ew.WIC}: {[p.name for p in sorted(ew.WIC.glob('train*'))]}")
val = [json.loads(l) for l in open(ew.WIC / "val.jsonl", encoding="utf-8") if l.strip()]
wic_words = {str(r["word"]).lower() for r in val}

word_dir = ROOT / "data/raw/semcor_words"
ours = {}
for p in glob.glob(str(word_dir / "*.json")):
    if p.endswith("_manifest.json"):
        continue
    d = json.load(open(p))
    ours[Path(p).stem] = str(d["target_word"]).lower()
probe = set()
try:
    from transformers import AutoTokenizer
    from src.models.hf_loader import MODEL_PATHS
    from src.finetune.sense_probe import FixedSenseProbe
    tok = AutoTokenizer.from_pretrained(MODEL_PATHS["llama-3-8b"])
    probe = {ours[w] for w in FixedSenseProbe(tok, "cpu").words if w in ours}
except Exception as e:                              # the probe words need a tokenizer; report if unavailable
    print(f"(probe words not available: {e})")

all_overlap = sorted(wic_words & set(ours.values()))
print(f"WiC validation target words: {len(wic_words)}")
print(f"overlap with our 1,000 SemCor target words: {len(all_overlap)} -> {all_overlap[:40]}{' ...' if len(all_overlap) > 40 else ''}")
if probe:
    po = sorted(wic_words & probe)
    print(f"overlap with the 50 held-out probe words: {len(po)} -> {po}")
    n_items = sum(str(r['word']).lower() in probe for r in val)
    print(f"WiC validation items whose target is a probe word: {n_items}")
