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
notebook.ipynb              executed Colab run: all outputs + inferences   <- deliverable
notebook.html               HTML export of notebook.ipynb                 <- deliverable
notebook_template.ipynb     same notebook, no outputs (generated)
submission/Assignment1B_V5.zip  the 4 deliverables, ready to upload    <- submit this
scripts/build_corpus.py     Part A cleaning pipeline (also embedded in the notebook)
scripts/validate_dataset.py Part B1 quality checks + split (also embedded)
scripts/make_notebook.py    regenerates notebook_template.ipynb from the scripts
results/                    CSVs written by the notebook on Colab
```

## How to run

1. Upload this folder **without `.venv/`** to Google Drive as `MyDrive/llm-assignment-1b`.
2. Open `notebook_template.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all* (about 30 min on a T4). The notebook downloads the PDFs itself.
4. Write your own inferences in every **✍️ Your inference** cell, using your actual numbers.
5. *File → Download → .ipynb*, then export to HTML: `jupyter nbconvert --to html notebook.ipynb`.

Local (no GPU needed) for Part A and B1 only:
```
python scripts/build_corpus.py        # rebuild domain_corpus/ and print stats
python scripts/validate_dataset.py    # check the dataset, write data/ split
python scripts/make_notebook.py       # regenerate notebook_template.ipynb after editing scripts
```

## Status

All cells were run on a Colab T4 (16 Dec 2026). Key results:

| Part | Result |
|---|---|
| A1 Corpus cleaning | 2,763 → 2,555 pages, 636,297 words; length filter removed the most (77 pages) |
| A2 Baseline | ~20 tok/s bf16; verbose, truncated at 150 tokens, wrong swap rule |
| B1 Dataset | 61 pairs, all checks pass, 49/12 split; 12-pair spot-check against cited pages |
| B2 QLoRA (Adapter B) | 2.18M trainable (0.141%), 10 epochs / 70 steps, 3.2 min, 2.56 GB; eval loss 2.689 → 2.407 (flat after epoch 7) |
| B3 Comparison | adapter concise and on-style, but one new factual error (masking) |
| C1 Decoding | greedy chosen; beam 2× slower; Temp 1.3 incoherent |
| C2 Speculative | 0.64× (slower); bf16 outputs not identical |
| C3 4-bit + cost | bf16 ₹53.79/1M (4.05 GB, 18.07 tok/s) · 4-bit ₹62.98 (2.20 GB) · 4-bit+spec ₹80.22 |

## Submission

Upload `submission/Assignment1B_V5.zip`. It contains `notebook.ipynb` (with outputs and inferences), `notebook.html`, `instruction_dataset.jsonl` and `domain_corpus/*.txt`.
