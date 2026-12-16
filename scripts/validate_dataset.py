"""Part B1: quality checks and the 80/20 split for instruction_dataset.jsonl.

Checks (from the assignment and the instructor notes):
  - every row has non-empty `instruction` and `response`
  - responses are at least MIN_RESPONSE_WORDS words long
  - no duplicate instructions
  - no single question template (the first 3 words of the instruction) covers more than 20% of rows
  - every source document is represented
Then it writes data/train.jsonl and data/eval.jsonl with a fixed seed.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

MIN_RESPONSE_WORDS = 30
MAX_TEMPLATE_SHARE = 0.20
SEED = 42


def template_of(instruction, n=3):
    return " ".join(instruction.lower().replace("?", "").split()[:n])


def main(path, corpus_dir, out_dir):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    problems = []

    for i, r in enumerate(rows):
        if not r.get("instruction", "").strip() or not r.get("response", "").strip():
            problems.append(f"row {i}: missing instruction/response")
        n = len(r["response"].split())
        if n < MIN_RESPONSE_WORDS:
            problems.append(f"row {i}: response only {n} words")

    dupes = [k for k, c in Counter(r["instruction"].strip().lower() for r in rows).items() if c > 1]
    problems += [f"duplicate instruction: {d}" for d in dupes]

    templates = Counter(template_of(r["instruction"]) for r in rows)
    top_t, top_c = templates.most_common(1)[0]
    if top_c / len(rows) > MAX_TEMPLATE_SHARE:
        problems.append(f"template '{top_t}' covers {top_c / len(rows):.0%} of rows (> {MAX_TEMPLATE_SHARE:.0%})")

    corpus_docs = {p.stem for p in Path(corpus_dir).glob("*.txt")}
    covered = Counter(r.get("source") for r in rows)
    missing = corpus_docs - set(covered)
    problems += [f"no pairs from source document {m}" for m in sorted(missing)]

    resp_words = [len(r["response"].split()) for r in rows]
    instr_words = [len(r["instruction"].split()) for r in rows]
    print(f"Pairs: {len(rows)}")
    print(f"Response words: min {min(resp_words)}, mean {sum(resp_words) / len(rows):.1f}, max {max(resp_words)}")
    print(f"Instruction words: mean {sum(instr_words) / len(rows):.1f}")
    print(f"Distinct 3-word templates: {len(templates)}; most common '{top_t}' = {top_c} ({top_c / len(rows):.0%})")
    print("Top 5 templates:", templates.most_common(5))
    print("Question types:", dict(Counter(r.get("type") for r in rows)))
    print("Pairs per source:")
    for doc, c in sorted(covered.items()):
        print(f"  {c:3d}  {doc}")
    print("\nQuality checks:", "ALL PASSED" if not problems else "")
    for p in problems:
        print("  FAIL:", p)

    rng = random.Random(SEED)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_train = int(round(0.8 * len(rows)))
    train, evals = [rows[i] for i in idx[:n_train]], [rows[i] for i in idx[n_train:]]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("eval.jsonl", evals)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSplit (seed={SEED}): train={len(train)}, eval={len(evals)} -> {out}/")
    return not problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="instruction_dataset.jsonl")
    ap.add_argument("--corpus", default="domain_corpus")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    raise SystemExit(0 if main(a.data, a.corpus, a.out) else 1)
