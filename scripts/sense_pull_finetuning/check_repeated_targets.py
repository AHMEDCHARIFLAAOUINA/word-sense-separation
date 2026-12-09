"""Which occurrence carries the SemCor annotation when a probe sentence contains the target word twice.

    pip install nltk; python -c "import nltk; nltk.download('semcor'); nltk.download('wordnet')"
    python scripts/sense_pull_finetuning/check_repeated_targets.py data/raw/semcor_words
"""
import json, random, re, sys
from nltk.corpus import semcor
from nltk.tree import Tree
D = sys.argv[1]
words = [w["word"] for w in json.load(open(f"{D}/_manifest.json"))["words"]]
rng = random.Random(12345); rng.shuffle(words)
targets = []
for w in words[:50]:
    d = json.load(open(f"{D}/{w}.json")); t = d["target_word"]
    for s, lab in zip(d["sentences"], d["labels"]):
        if len(re.findall(r"\b" + re.escape(t) + r"\b", s, flags=re.I)) > 1:
            targets.append((w, t, s[len(d["prefix"]):], lab))
print(len(targets), "sentences")
key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
want = {key(s): i for i, (_, _, s, _) in enumerate(targets)}
found = {}
for sent in semcor.tagged_sents(tag="sem"):
    toks = []
    for ch in sent:
        if isinstance(ch, Tree):
            lab = ch.label()
            syn = None
            try: syn = lab.synset().name()
            except Exception: pass
            leaves = ch.leaves() if not isinstance(ch[0], Tree) else ch[0].leaves()
            toks.append((" ".join(leaves), syn))
        else:
            toks.append((" ".join(ch), None))
    k = key(" ".join(t for t, _ in toks))
    if k in want and want[k] not in found:
        found[want[k]] = toks
for i, (w, t, s, lab) in enumerate(targets):
    toks = found.get(i)
    if toks is None:
        print(f"[{w}] NOT FOUND: {s[:90]}"); continue
    occ = [(tok, syn) for tok, syn in toks if re.search(r"\b" + re.escape(t) + r"\b", tok, flags=re.I)]
    first_ok = occ[0][1] == lab if occ else None
    print(f"[{w}] label {lab} | occurrences: {occ} | first occurrence has label: {first_ok}")
