# Assignment 1B: Domain LLM Adaptation & Production Optimization

**Variant V5: IT Helpdesk & Incident Resolution Bot.** Corpus: 6 Red Hat RHEL 9 admin guides plus the Ubuntu Server docs.

Pipeline: Domain PDFs → clean text → instruction dataset → QLoRA fine-tune → decoding / speculative decoding / 4-bit quantization → cost per 1M tokens.

Models: `Qwen/Qwen2.5-1.5B-Instruct` (target) and `Qwen/Qwen2.5-0.5B-Instruct` (draft), on a Colab T4.

## Folder layout

```
docs/                       assignment PDFs, instructor notes, LLM generation prompt
raw_pdfs/                   7 source PDFs (2,763 pages)
domain_corpus/*.txt         cleaned corpus, one file per document        <- deliverable
instruction_dataset.jsonl   61 instruction/response pairs                <- deliverable
data/train.jsonl, eval.jsonl  80/20 split (seed 42): 49 / 12
notebook.ipynb              the whole assignment (run on Colab)           <- deliverable
scripts/build_corpus.py     Part A cleaning pipeline (also embedded in the notebook)
scripts/validate_dataset.py Part B1 quality checks + split (also embedded)
scripts/make_notebook.py    regenerates notebook.ipynb from the scripts
results/                    CSVs written by the notebook on Colab
```

## How to run

1. Upload this folder **without `.venv/`** to Google Drive as `MyDrive/llm-assignment-1b`.
2. Open `notebook.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all* (about 20–30 min). Allow Drive access when asked.
4. Write your own inferences in every **✍️ Your inference** cell, using your actual numbers.
5. *File → Download → .ipynb*, then export to HTML: `jupyter nbconvert --to html notebook.ipynb`.

Local (no GPU needed) for Part A and B1 only:
```
python scripts/build_corpus.py        # rebuild domain_corpus/ and print stats
python scripts/validate_dataset.py    # check the dataset, write data/ split
python scripts/make_notebook.py       # regenerate the notebook after editing scripts
```

## Status

| Part | Done | Still for you to do |
|---|---|---|
| A1 Corpus cleaning | ✅ pipeline + stats (2,763 → 2,555 pages) | write the inference |
| A2 Baseline | ✅ code | run on Colab, write the inference |
| B1 Dataset | ✅ 61 pairs, all checks pass, 49/12 split | **spot-check 10–15 pairs yourself** |
| B2 QLoRA (Adapter B) | ✅ code (CPU smoke-tested) | run, write the inference |
| B3 Comparison | ✅ code | write the inference |
| C1 Decoding | ✅ code | write the 100-word analysis |
| C2 Speculative | ✅ code | write the observations |
| C3 4-bit + cost | ✅ code | write the 2–3 sentence recommendation |
