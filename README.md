# Assignment 1B: Domain LLM Adaptation & Production Optimization

Pipeline: Domain PDFs → clean text → instruction dataset → QLoRA fine-tune → decoding / speculative decoding / 4-bit quantization → cost per 1M tokens.

## Folder layout

```
docs/            assignment PDFs + extra instructor notes
raw_pdfs/        downloaded source PDFs (≥ 5 docs, ≥ 300 pages total)
domain_corpus/   cleaned .txt files, one per document (deliverable)
instruction_dataset.jsonl   (deliverable, ≥ 40–50 pairs)
notebook.ipynb + notebook.html   (deliverables)
```

## Checklist

### Part A: Data + baseline (2 marks)
- [ ] Pick a variant (V1–V6, or a custom one with its own template doc)
- [ ] Download ≥ 5 PDFs, ≥ 300 pages total, into `raw_pdfs/`
- [ ] Extract text page by page → `domain_corpus/*.txt`
- [ ] Length filter (justify the threshold), dedup (hashing / similarity), English filter (e.g. `langdetect`)
- [ ] Report stats before/after each step and say which step removed the most
- [ ] Load the base model in bf16; print params, layers, hidden size, vocab size
- [ ] Run 3 domain prompts (no system prompt) and save the outputs (baseline)

### Part B: QLoRA (5 marks)
- [ ] B1: build the JSONL (instruction, response) from the corpus only; ≥ 30-word responses; mixed question types; template < 20%
- [ ] B1: 80/20 split with a fixed seed; report the counts; show the prompt template + 5 samples if you used an LLM
- [ ] B2: train ONE adapter (A, B or C) with 4-bit bitsandbytes + peft + chat template; report the hyperparameters
- [ ] B3: baseline vs adapter on the same 3 prompts, side by side, with analysis

### Part C: Inference (8 marks)
- [ ] C1: greedy, beam, top-k, top-p, 3 temperatures; max_new_tokens=150; record text + tok/s; fill the table; 100-word analysis
- [ ] C2: speculative decoding with a smaller draft model of the same family (`assistant_model=`); report the speed and quality change
- [ ] C3: NF4 4-bit; 10 prompts; peak VRAM + tok/s; cost table for bf16 / 4-bit / 4-bit+spec; 2–3 sentence recommendation
