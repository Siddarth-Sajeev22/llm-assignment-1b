"""Part A, Step 1: domain data collection and cleaning.

Reads every PDF in raw_pdfs/, extracts the text page by page, runs the
cleaning steps below and writes one cleaned .txt file per document to
domain_corpus/. It prints corpus statistics after every step.

Steps:
  0. Extraction         page-by-page text with PyMuPDF
  1. Normalisation      strip running headers/footers, fix hyphenation, whitespace
  2. Boilerplate filter drop table-of-contents and legal-notice pages
  3. Length filter      drop pages with < MIN_PAGE_WORDS words
  4. Deduplication      exact (SHA-256 of normalised text), then near-duplicate
                        (MinHash LSH on 5-word shingles, Jaccard >= NEAR_DUP_THRESHOLD)
  5. Language filter    keep pages that langdetect labels English with p >= MIN_EN_PROB
  6. Document filter    drop whole documents with < MIN_DOC_WORDS words left
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf
from datasketch import MinHash, MinHashLSH
from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0  # make langdetect deterministic

MIN_PAGE_WORDS = 60        # below this a page is a title page, a blank page or a figure caption
MIN_DOC_WORDS = 2000       # a document must still hold a few pages of real text
NEAR_DUP_THRESHOLD = 0.85  # Jaccard similarity above which two pages count as the same
MIN_EN_PROB = 0.80         # langdetect probability needed for "English"
HEADER_FOOTER_RATIO = 0.30 # a short line on >= 30% of a document's pages is a running header/footer


def words(text):
    return re.findall(r"\S+", text)


def extract_pages(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def normalise_document(pages):
    """Remove running headers/footers and fix line-level noise."""
    line_counts = Counter()
    for text in pages:
        unique = {re.sub(r"\d+", "#", l.strip()) for l in text.splitlines() if 0 < len(l.strip()) <= 80}
        line_counts.update(unique)
    cutoff = max(3, HEADER_FOOTER_RATIO * len(pages))
    repeated = {l for l, c in line_counts.items() if c >= cutoff}

    cleaned = []
    for text in pages:
        kept = [l.rstrip() for l in text.splitlines()
                if re.sub(r"\d+", "#", l.strip()) not in repeated]
        t = "\n".join(kept)
        t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)       # join words split across lines
        t = re.sub(r"[ \t]+", " ", t)                # collapse spaces
        t = re.sub(r"\n{3,}", "\n\n", t)             # collapse blank lines
        t = re.sub(r"[^\x09\x0A\x20-\x7E -ɏ‐-‧]", "", t)  # drop odd glyphs
        cleaned.append(t.strip())
    return cleaned


TOC_LINE = re.compile(r"(\.{4,}|\s)\s*\d+\s*$")
DOT_LEADER = re.compile(r"^\s*(\.\s?){8,}")
LEGAL_MARKERS = ("Legal Notice", "Creative Commons Attribution", "trademarks of Red Hat", "Linux® is the registered trademark")


def is_boilerplate(text):
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return True
    toc_like = sum(1 for l in lines if TOC_LINE.search(l) and len(l) < 120)
    if toc_like / len(lines) > 0.5 and len(lines) > 8:
        return True
    dot_leaders = sum(1 for l in lines if DOT_LEADER.match(l))
    if dot_leaders >= 3 or (text.count("Table of Contents") >= 1 and dot_leaders >= 1):
        return True
    numbered_headings = sum(1 for l in lines if re.match(r"^(CHAPTER \d+\.|\d+(\.\d+)+\.?\s+[A-Z])", l))
    if numbered_headings / len(lines) > 0.6 and len(lines) > 10:
        return True
    return sum(m in text for m in LEGAL_MARKERS) >= 2


def dedup_key(text):
    norm = re.sub(r"\d+", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode()).hexdigest()


def minhash(text, num_perm=128):
    toks = [w.lower() for w in words(text)]
    m = MinHash(num_perm=num_perm)
    for i in range(max(1, len(toks) - 4)):
        m.update(" ".join(toks[i:i + 5]).encode())
    return m


def english_prob(text):
    # Ignore lines that look like commands or code, so command-heavy pages are not mislabelled
    prose = "\n".join(l for l in text.splitlines()
                      if not re.match(r"^\s*([#$]|\w+\s*=|[{}\[\]<>/])", l))
    sample = prose if len(words(prose)) >= 20 else text
    try:
        return next((l.prob for l in detect_langs(sample[:3000]) if l.lang == "en"), 0.0)
    except Exception:
        return 0.0


def stats(label, pages):
    docs = {p["doc"] for p in pages}
    n_words = sum(len(words(p["text"])) for p in pages)
    return {"step": label, "documents": len(docs), "pages": len(pages), "words": n_words}


def build(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    pdfs = sorted(raw_dir.glob("*.pdf"))
    history, removed_log = [], {}

    # 0. Extraction
    pages = []
    for pdf in pdfs:
        for i, t in enumerate(extract_pages(pdf), start=1):
            pages.append({"doc": pdf.stem, "page": i, "text": t})
    history.append(stats("0. Raw extraction", pages))

    # 1. Normalisation (per document)
    by_doc = {}
    for p in pages:
        by_doc.setdefault(p["doc"], []).append(p)
    for doc_pages in by_doc.values():
        for p, t in zip(doc_pages, normalise_document([p["text"] for p in doc_pages])):
            p["text"] = t
    history.append(stats("1. Normalisation (headers/footers)", pages))

    def apply(label, keep_fn):
        nonlocal pages
        before = len(pages)
        pages = [p for p in pages if keep_fn(p)]
        removed_log[label] = before - len(pages)
        history.append(stats(label, pages))

    # 2. Boilerplate (TOC / legal pages)
    apply("2. Boilerplate filter (TOC/legal)", lambda p: not is_boilerplate(p["text"]))

    # 3. Length filter
    apply(f"3. Length filter (>= {MIN_PAGE_WORDS} words/page)", lambda p: len(words(p["text"])) >= MIN_PAGE_WORDS)

    # 4a. Exact deduplication
    seen = set()
    def first_seen(p):
        k = dedup_key(p["text"])
        if k in seen:
            return False
        seen.add(k)
        return True
    apply("4a. Exact dedup (SHA-256)", first_seen)

    # 4b. Near-duplicate deduplication
    lsh = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=128)
    def not_near_dup(p):
        m = minhash(p["text"])
        if lsh.query(m):
            return False
        lsh.insert(f'{p["doc"]}#{p["page"]}', m)
        return True
    apply(f"4b. Near-dup (MinHash Jaccard >= {NEAR_DUP_THRESHOLD})", not_near_dup)

    # 5. Language filter
    apply(f"5. Language filter (langdetect en >= {MIN_EN_PROB})", lambda p: english_prob(p["text"]) >= MIN_EN_PROB)

    # 6. Document-level length filter
    doc_words = Counter()
    for p in pages:
        doc_words[p["doc"]] += len(words(p["text"]))
    apply(f"6. Document filter (>= {MIN_DOC_WORDS} words/doc)", lambda p: doc_words[p["doc"]] >= MIN_DOC_WORDS)

    # Write one .txt file per document, page by page
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    for doc in sorted({p["doc"] for p in pages}):
        doc_pages = [p for p in pages if p["doc"] == doc]
        with open(out_dir / f"{doc}.txt", "w", encoding="utf-8") as f:
            for p in doc_pages:
                f.write(f"=== Page {p['page']} ===\n{p['text']}\n\n")

    per_doc = []
    raw_counts = Counter(p["doc"] for p in [{"doc": pdf.stem} for pdf in pdfs for _ in range(pymupdf.open(pdf).page_count)])
    kept_counts = Counter(p["doc"] for p in pages)
    for pdf in pdfs:
        per_doc.append({"document": pdf.stem, "raw_pages": raw_counts[pdf.stem],
                        "kept_pages": kept_counts[pdf.stem], "kept_words": doc_words[pdf.stem]})
    return history, removed_log, per_doc


def print_table(rows):
    cols = list(rows[0])
    width = {c: max(len(c), *(len(f"{r[c]:,}" if isinstance(r[c], int) else str(r[c])) for r in rows)) for c in cols}
    fmt = lambda v: f"{v:,}" if isinstance(v, int) else str(v)
    print("  ".join(c.ljust(width[c]) for c in cols))
    print("  ".join("-" * width[c] for c in cols))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(width[c]) for c in cols))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw_pdfs")
    ap.add_argument("--out", default="domain_corpus")
    args = ap.parse_args()
    history, removed, per_doc = build(args.raw, args.out)
    print("Corpus statistics after each step\n")
    print_table(history)
    biggest = max(removed, key=removed.get)
    print(f"\nStep that removed the most pages: {biggest} ({removed[biggest]:,} pages)\n")
    print("Per-document summary\n")
    print_table(per_doc)
    Path("corpus_stats.json").write_text(json.dumps({"history": history, "removed": removed, "per_doc": per_doc}, indent=2))
