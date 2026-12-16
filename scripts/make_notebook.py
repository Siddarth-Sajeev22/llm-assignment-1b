"""Builds notebook_template.ipynb: a clean, output-free copy of the Colab notebook.

notebook.ipynb in the repo root is the executed Colab run (outputs + written
inferences), so this script writes to a separate file and never overwrites it.

The Part A cleaning code and the Part B1 validation code are copied verbatim from
scripts/build_corpus.py and scripts/validate_dataset.py, so the notebook and the
scripts never drift apart. Re-run this after editing either script:
    python scripts/make_notebook.py
"""

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


def script_body(name):
    """A script's source without its `if __name__ == "__main__":` block."""
    src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    return re.split(r'\nif __name__ == "__main__":', src)[0].rstrip() + "\n"


cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

YOUR_TURN = "> ✍️ **Your inference (write this yourself after running the cells above):**"

# ---------------------------------------------------------------- Title / setup
md(r'''
# Assignment 1B: Domain LLM Adaptation & Production Optimization
**Enterprise Variant V5: IT Helpdesk & Incident Resolution Bot**

Pipeline: Domain PDFs → cleaned corpus → instruction dataset → QLoRA fine-tuning → decoding strategies → speculative decoding → 4-bit quantization → cost per 1M tokens.

| Item | Choice |
|---|---|
| Hardware | Google Colab **T4 (16 GB)**, billed at ₹3.50/hr in the cost formula |
| Target / base model | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B params, chat-tuned, fits on a T4 in bf16) |
| Draft model (speculative decoding) | `Qwen/Qwen2.5-0.5B-Instruct`: same tokenizer and vocabulary as the target, so it can act as the assistant model |
| Tokenizer | the Qwen2.5 tokenizer, used in every step |
| Adapter | **Adapter B (Balanced)**: r=16, alpha=32, `q_proj`, `v_proj` |

**How to run:** open this notebook in Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. The notebook is self-contained: it downloads the source PDFs from their official URLs and writes the instruction dataset from the cell below, so nothing has to be uploaded.
''')

code(r'''
!pip install -q -U transformers peft bitsandbytes accelerate datasets pymupdf langdetect datasketch
''')

code(r'''
import os, subprocess

PROJECT_DIR = "/content/llm-assignment-1b"
os.makedirs(f"{PROJECT_DIR}/raw_pdfs", exist_ok=True)
os.chdir(PROJECT_DIR)
os.makedirs("results", exist_ok=True)

RHEL = "https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/pdf"
SOURCES = {
    f"rhel9_{g}.pdf": f"{RHEL}/{g}/Red_Hat_Enterprise_Linux-9-{t}-en-US.pdf"
    for g, t in [
        ("configuring_basic_system_settings", "Configuring_basic_system_settings"),
        ("managing_storage_devices", "Managing_storage_devices"),
        ("configuring_and_managing_networking", "Configuring_and_managing_networking"),
        ("security_hardening", "Security_hardening"),
        ("managing_file_systems", "Managing_file_systems"),
        ("monitoring_and_managing_system_status_and_performance", "Monitoring_and_managing_system_status_and_performance"),
    ]
}
SOURCES["ubuntu_server_docs.pdf"] = "https://documentation.ubuntu.com/server/_/downloads/en/latest/pdf/"

for name, url in SOURCES.items():
    path = f"raw_pdfs/{name}"
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSL", "-m", "180", "-o", path, url], check=True)
    print(f"{os.path.getsize(path) / 1e6:6.1f} MB  {name}")
''')

code("%%writefile instruction_dataset.jsonl\n" + (ROOT / "instruction_dataset.jsonl").read_text(encoding="utf-8").strip() + "\n")

code(r'''
import gc, json, time, random
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig, set_seed

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HOURLY_RATE_INR = 3.50          # T4. Change to 12.00 if you run on an A100.
SEED = 42
MAX_NEW_TOKENS = 150

set_seed(SEED)
assert torch.cuda.is_available(), "Switch the Colab runtime to a GPU (T4)."
gpu = torch.cuda.get_device_properties(0)
print(f"GPU: {gpu.name}  |  VRAM: {gpu.total_memory / 1e9:.1f} GB  |  torch {torch.__version__}")
print("Native bf16 support:", torch.cuda.is_bf16_supported())

pd.set_option("display.max_colwidth", None)
''')

# ---------------------------------------------------------------- Part A Step 1
md(r'''
---
# PART A: Domain Data Collection & Instruction Dataset

## Step 1: Domain Data Collection & Cleaning

**Sources (V5 list: Red Hat RHEL docs and Ubuntu Server docs), 7 PDFs, 2,763 pages:**

| File | Source |
|---|---|
| `rhel9_configuring_and_managing_networking.pdf` | docs.redhat.com, RHEL 9 |
| `rhel9_configuring_basic_system_settings.pdf` | docs.redhat.com, RHEL 9 |
| `rhel9_managing_file_systems.pdf` | docs.redhat.com, RHEL 9 |
| `rhel9_managing_storage_devices.pdf` | docs.redhat.com, RHEL 9 |
| `rhel9_monitoring_and_managing_system_status_and_performance.pdf` | docs.redhat.com, RHEL 9 |
| `rhel9_security_hardening.pdf` | docs.redhat.com, RHEL 9 |
| `ubuntu_server_docs.pdf` | documentation.ubuntu.com/server |

**Cleaning pipeline and thresholds:**
1. **Extraction:** PyMuPDF, page by page; each document becomes one `.txt` file with `=== Page N ===` markers.
2. **Normalisation:** short lines that repeat on ≥30% of a document's pages (running headers/footers such as chapter titles and page numbers) are removed, hyphenated line breaks are joined, and whitespace is collapsed.
3. **Boilerplate filter:** table-of-contents pages (dot leaders, mostly numbered headings) and legal-notice pages are dropped. They contain words but no answerable content.
4. **Length filter:** pages with **< 60 words** are dropped. Below that a page is almost always a title page, a blank page, a figure or a section divider. 60 words is about 3–4 sentences, the smallest unit that can support a Q&A pair.
5. **Deduplication:** (a) exact duplicates by **SHA-256** of the lower-cased, digit-stripped text, so pages that differ only in page numbers also match; (b) near-duplicates by **MinHash LSH** on 5-word shingles with **Jaccard ≥ 0.85** (`datasketch`). The documentation repeats procedures, for example the same nmcli steps for each interface type.
6. **Language filter:** `langdetect` (seeded for determinism) must give English a probability **≥ 0.80**. Command and code lines are ignored first, so command-heavy pages are not mislabelled.
7. **Document filter:** documents with fewer than 2,000 words left would be dropped.
''')

code(script_body("build_corpus.py"))

code(r'''
history, removed, per_doc = build("raw_pdfs", "domain_corpus")
print("Corpus statistics after each cleaning step\n")
print_table(history)
biggest = max(removed, key=removed.get)
print(f"\nStep that removed the most pages: {biggest} ({removed[biggest]:,} pages)\n")
print("Per-document summary\n")
print_table(per_doc)
print("\nFiles written:", sorted(os.listdir("domain_corpus")))
''')

code(r'''
import matplotlib.pyplot as plt

h = pd.DataFrame(history)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
ax[0].barh(h["step"], h["pages"], color="#4C72B0"); ax[0].invert_yaxis(); ax[0].set_title("Pages after each step")
ax[1].barh(h["step"], h["words"], color="#55A868"); ax[1].invert_yaxis(); ax[1].set_title("Words after each step")
for a in ax: a.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.show()
''')

md(YOUR_TURN + r'''
>
> - Which step removed the most pages, and why does that make sense for vendor PDF manuals? (Look at what those pages contained.)
> - Normalisation removed words but no pages. What was it removing?
> - Why did the language filter remove so little, and what might it have wrongly removed without the code-line handling?
> - Is the final corpus size (pages and words) enough for ~60 instruction pairs? Comfortably above the 300-page minimum?
''')

# ---------------------------------------------------------------- Part A Step 2
md(r'''
## Step 2: Baseline Model Output (bf16, no system prompt)

**Prompt format:** Qwen's chat template automatically adds a default system prompt ("You are Qwen, created by Alibaba Cloud…") when none is given. The assignment asks for **no system prompt**, so prompts are built by hand in Qwen's ChatML format with only a user turn. The fine-tuning data uses exactly the same format, so the baseline and the adapter see identical inputs.
''')

code(r'''
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
STOP_IDS = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])

def format_prompt(user_msg):
    """ChatML with a user turn only: no system prompt."""
    return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

EVAL_PROMPTS = [
    "What is the correct way to configure a static IPv4 address and DNS servers on Ubuntu Server using netplan?",
    "On RHEL 9 a service must start automatically at boot. How do I enable it, and how is masking a service different from disabling it?",
    "Our RHEL 9 server has 16 GB of RAM. How much swap space should we configure, and why shouldn't swap replace adding more RAM?",
]
# 7 more for the 10-prompt benchmark in Part C Step 3
EXTRA_PROMPTS = [
    "How do I change the passphrase of a LUKS encrypted disk on RHEL?",
    "Which TuneD profile should a RHEL virtual machine use, and how do I apply it?",
    "How do I allow SSH only from the 192.168.0.0/24 subnet using ufw on Ubuntu?",
    "How can I check whether RHEL 9 is actually running in FIPS mode?",
    "How do I extend an LVM logical volume and its filesystem on Ubuntu Server?",
    "Should I use XFS or ext4 for a large multi-threaded database volume on RHEL 9?",
    "How do I set up AIDE file integrity checking on RHEL 9?",
]
BENCH_PROMPTS = EVAL_PROMPTS + EXTRA_PROMPTS

def gen_config(**kw):
    """A clean GenerationConfig. Qwen ships defaults (top_p=0.8, top_k=20, temperature=0.7,
    repetition_penalty=1.05) that would silently change every strategy, so we start from scratch."""
    base = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1, top_k=None, top_p=None,
                temperature=None, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=STOP_IDS)
    base.update(kw)
    return GenerationConfig(**base)

@torch.inference_mode()
def generate(model, user_msg, config, assistant_model=None, seed=SEED):
    set_seed(seed)
    inputs = tokenizer(format_prompt(user_msg), return_tensors="pt").to(model.device)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**inputs, generation_config=config, assistant_model=assistant_model)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    new = out[0, inputs["input_ids"].shape[1]:]
    return {"text": tokenizer.decode(new, skip_special_tokens=True).strip(),
            "new_tokens": int(new.shape[0]), "seconds": dt, "tok_per_s": new.shape[0] / dt}

def cleanup():
    """Call after `del`-ing models so their VRAM is really released."""
    gc.collect(); torch.cuda.empty_cache()

def md_cell(text):
    """Make model output safe inside a markdown table cell."""
    return text.replace("|", "\\|").replace("\n", "<br>")
''')

code(r'''
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
base_model.eval()

cfg = base_model.config
arch = {
    "Total parameters": f"{sum(p.numel() for p in base_model.parameters()):,}",
    "Decoder layers": cfg.num_hidden_layers,
    "Hidden size": cfg.hidden_size,
    "Attention heads (Q / KV)": f"{cfg.num_attention_heads} / {cfg.num_key_value_heads}",
    "Intermediate (MLP) size": cfg.intermediate_size,
    "Vocabulary size (config)": cfg.vocab_size,
    "Tokenizer length": len(tokenizer),
    "Max position embeddings": cfg.max_position_embeddings,
    "Dtype": str(next(base_model.parameters()).dtype),
}
pd.DataFrame(arch.items(), columns=["Property", "Value"])
''')

code(r'''
_ = generate(base_model, "Hello", gen_config(max_new_tokens=8))   # warm-up (CUDA kernels, caches)

baseline = []
for i, p in enumerate(EVAL_PROMPTS, 1):
    r = generate(base_model, p, gen_config())          # greedy, max_new_tokens=150
    baseline.append({"prompt_id": i, "prompt": p, "baseline_output": r["text"],
                     "new_tokens": r["new_tokens"], "tok_per_s": round(r["tok_per_s"], 1)})
    print(f"### Prompt {i}: {p}\n{r['text']}\n")

baseline_df = pd.DataFrame(baseline)
baseline_df.to_csv("results/baseline_outputs.csv", index=False)
baseline_df
''')

md(YOUR_TURN + r'''
>
> - Does the base model answer in IT-helpdesk terms (correct commands and file paths, RHEL vs Ubuntu specifics)?
> - Any hallucinated commands or flags? Does it hedge or ramble? Does it get cut off at 150 tokens?
> - Note the facts in the corpus it misses (e.g. the 8–64 GB → ≥4 GB swap rule, `systemctl enable --now`, `netplan generate` before `apply`).
''')

# ---------------------------------------------------------------- Part B1
md(r'''
---
# PART B: Instruction Fine-Tuning with QLoRA

## B1: Instruction Dataset Creation

**Method:** synthetic generation with an external LLM (Claude, Anthropic), using passages retrieved from the cleaned `domain_corpus/*.txt` files only, followed by manual verification against the source pages. Each row stores its `source` document and `page` so it can be traced back.

**Exact prompt template used:**
```
You are building a supervised fine-tuning dataset for an internal IT helpdesk assistant
(enterprise variant V5: IT Helpdesk & Incident Resolution Bot).

Read the text below and generate 1-2 instruction-response pairs in JSON format based ONLY
on this text. Each entry must have "instruction" and "response" keys.

Rules:
- The instruction is a question a sysadmin or helpdesk engineer would realistically ask.
  Vary the phrasing and the question type (factual, procedural, comparative,
  troubleshooting); do not start every question the same way.
- Each response must be a concise 1-3 sentence answer in your own words. Do not copy
  text verbatim.
- Each response must be at least 30 words.
- Do not add any fact, command or number that is not present in the text.

SOURCE DOCUMENT: {doc_name}  (page {page})
TEXT:
{passage}
```

**Dataset size:** 61 pairs (49 train / 12 eval). With a 1.5B model and only LoRA weights trainable (about 2.2M parameters, 0.14%), a few dozen high-quality, varied, grounded pairs are enough to shift the answer *style* (concise, procedural, RHEL/Ubuntu-specific) without overfitting badly in a few epochs. On a T4 one epoch takes seconds, so the limiting factor is quality, not compute. The token statistics below confirm that every example fits comfortably in the 512-token training window.

**Quality checks** (from the instructor notes): responses ≥ 30 words, no duplicate instructions, no 3-word question template above 20%, every source document covered, and a mix of factual, procedural, comparative and troubleshooting questions.
''')

code(script_body("validate_dataset.py"))

code(r'''
ok = main("instruction_dataset.jsonl", "domain_corpus", "data")
assert ok, "Fix the dataset before training"

rows = [json.loads(l) for l in open("instruction_dataset.jsonl", encoding="utf-8")]
tok_lens = [len(tokenizer(format_prompt(r["instruction"]) + r["response"] + "<|im_end|>")["input_ids"]) for r in rows]
print(f"\nTokens per example (prompt + response, Qwen tokenizer): mean {sum(tok_lens)/len(tok_lens):.0f}, "
      f"max {max(tok_lens)}, total {sum(tok_lens):,}")
''')

code(r'''
print("5 sample instruction-response pairs:\n")
for r in random.Random(7).sample(rows, 5):
    print(f"[{r['type']}] ({r['source']}, p.{r['page']})\nQ: {r['instruction']}\nA: {r['response']}\n")
''')

md(r'''
> ✍️ **Spot-check (do this yourself):** open `instruction_dataset.jsonl`, pick 10–15 random rows, and check each answer against the cited `source` page in `domain_corpus/`. Record here how many you checked and whether any were wrong, too close to the source text, or missing context.
''')

# ---------------------------------------------------------------- Part B2
md(r'''
## B2: QLoRA Fine-Tuning (Adapter B: Balanced)

- **Base:** `Qwen2.5-1.5B-Instruct` loaded in 4-bit NF4 with bitsandbytes (compute dtype bf16), then `prepare_model_for_kbit_training`.
- **Adapter B:** r=16, alpha=32 (scaling = 2), target modules `q_proj` and `v_proj`, dropout 0.05.
- **SFT format:** the same no-system-prompt ChatML as the baseline, ending with `<|im_end|>`. **The loss is computed only on response tokens**: prompt tokens are masked with -100, so the model learns to answer rather than to repeat questions.
- **Why Adapter B:** with only 49 training examples, Adapter C's extra capacity mostly adds overfitting risk and VRAM, while Adapter A (r=8) may be too small to absorb new domain phrasing. B is the stated quality/cost middle ground.
- **Precision note:** T4 GPUs have no native bf16 tensor cores, so `Trainer(bf16=True)` refuses to run. The LoRA weights train in fp32 while the frozen 4-bit base computes in bf16 (via bnb), which works on any GPU.
''')

code(r'''
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from datasets import load_dataset
from transformers import Trainer, TrainingArguments

MAX_SEQ_LEN = 512
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)

del base_model; cleanup()
qmodel = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_cfg, device_map="cuda")
qmodel.config.use_cache = False
qmodel = prepare_model_for_kbit_training(qmodel, use_gradient_checkpointing=True)

lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(qmodel, lora_cfg)
model.print_trainable_parameters()
''')

code(r'''
def tokenize_example(r):
    prompt_ids = tokenizer(format_prompt(r["instruction"]), add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(format_prompt(r["instruction"]) + r["response"] + "<|im_end|>",
                         add_special_tokens=False)["input_ids"][:MAX_SEQ_LEN]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels[:len(full_ids)]}

ds = load_dataset("json", data_files={"train": "data/train.jsonl", "eval": "data/eval.jsonl"})
ds = ds.map(tokenize_example, remove_columns=ds["train"].column_names)
print(ds)

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda seq, v: seq + [v] * (n - len(seq))
    return {"input_ids": torch.tensor([pad(b["input_ids"], tokenizer.pad_token_id) for b in batch]),
            "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch])}

# Sanity check: show which tokens carry loss in the first example
ex = ds["train"][0]
print("\nTrained-on text:", tokenizer.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]))
''')

code(r'''
import math
EPOCHS, BATCH, GRAD_ACC = 10, 4, 2
total_steps = math.ceil(len(ds["train"]) / (BATCH * GRAD_ACC)) * EPOCHS
warmup = max(1, round(0.1 * total_steps))      # 10% warmup (warmup_ratio was removed in transformers v5)

args = TrainingArguments(
    output_dir="outputs/adapter_b_ckpt",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACC,          # effective batch size 8
    per_device_eval_batch_size=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=warmup,
    weight_decay=0.0,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="no",
    bf16=False, fp16=False,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    report_to="none",
    remove_unused_columns=False,
    label_names=["labels"],     # PeftModel hides the forward signature, so name the labels explicitly
    seed=SEED,
)
trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["eval"], data_collator=collate)

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
train_result = trainer.train()
train_minutes = (time.time() - t0) / 60
train_peak_vram = torch.cuda.max_memory_allocated() / 1e9

model.save_pretrained("outputs/adapter_b")
hyper = {"adapter": "B (r=16, alpha=32, q_proj+v_proj)", "epochs": args.num_train_epochs,
         "per-device batch": args.per_device_train_batch_size, "grad accumulation": args.gradient_accumulation_steps,
         "effective batch": args.per_device_train_batch_size * args.gradient_accumulation_steps,
         "learning rate": args.learning_rate, "scheduler": f"cosine, {warmup} warmup steps", "max seq length": MAX_SEQ_LEN,
         "optimizer": "paged_adamw_8bit", "total steps": train_result.global_step,
         "train time (min)": round(train_minutes, 2), "peak VRAM (GB)": round(train_peak_vram, 2),
         "final train loss": round(train_result.training_loss, 4)}
pd.DataFrame(hyper.items(), columns=["Hyperparameter", "Value"])
''')

code(r'''
log = pd.DataFrame(trainer.state.log_history)
tr = log.dropna(subset=["loss"]); ev = log.dropna(subset=["eval_loss"])
plt.figure(figsize=(7, 3.5))
plt.plot(tr["step"], tr["loss"], label="train loss", alpha=0.7)
plt.plot(ev["step"], ev["eval_loss"], "o-", label="eval loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.title("Adapter B: QLoRA training"); plt.legend(); plt.grid(alpha=0.3)
plt.show()
ev[["epoch", "eval_loss"]].reset_index(drop=True)
''')

md(YOUR_TURN + r'''
>
> - How did train and eval loss move? Is there a sign of overfitting (eval loss rising while train loss keeps falling)? Given that, were 10 epochs needed?
> - What fraction of parameters was trainable, and what does that mean for VRAM and adapter file size?
> - Peak VRAM and training time on the T4: what does that tell you about the cost of QLoRA vs full fine-tuning?
''')

# ---------------------------------------------------------------- Part B3
md(r'''
## B3: Evaluation: Baseline vs Adapter

For a fair comparison with the bf16 baseline, the trained adapter is loaded on a **bf16** copy of the base model, and both use greedy decoding with max_new_tokens=150 on the same 3 prompts.
''')

code(r'''
del trainer, model, qmodel; cleanup()

bf16_base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
ft_model = PeftModel.from_pretrained(bf16_base, "outputs/adapter_b").eval()

for i, p in enumerate(EVAL_PROMPTS):
    r = generate(ft_model, p, gen_config())
    baseline_df.loc[i, "adapter_output"] = r["text"]
baseline_df.to_csv("results/baseline_vs_adapter.csv", index=False)

from IPython.display import Markdown, display
for _, row in baseline_df.iterrows():
    display(Markdown(f"### Prompt {row.prompt_id}: {row.prompt}\n"
                     f"| Baseline (bf16) | Adapter B |\n|---|---|\n"
                     f"| {md_cell(row.baseline_output)} | {md_cell(row.adapter_output)} |"))
''')

md(YOUR_TURN + r'''
>
> For each prompt, compare: **correctness** (check against the corpus pages), **domain terminology** (correct commands and paths), **completeness**, **conciseness** (the training answers were 2–3 sentences), and **hallucinations**. Did anything get worse, e.g. less detail, or a confident wrong fact learned from the style?
''')

code(r'''
del ft_model, bf16_base; cleanup()
''')

# ---------------------------------------------------------------- Part C Step 1
md(r'''
---
# PART C: Inference Optimization & Production Metrics
As required, Part C uses the **base model from Part A** (bf16, no adapter) with fixed prompts, so differences come only from inference settings.

## Step 1: Decoding Strategies & Sampling

| Strategy | Settings |
|---|---|
| Greedy | `do_sample=False` |
| Beam search | `num_beams=4, early_stopping=True` |
| Top-K | `do_sample=True, top_k=50, temperature=1.0` |
| Top-P (nucleus) | `do_sample=True, top_p=0.9, top_k=0, temperature=1.0` |
| Temp 1 / 2 / 3 | `do_sample=True, temperature = 0.3 / 0.7 / 1.3` (pure temperature: `top_k=0, top_p=1.0`) |

All runs use `max_new_tokens=150`, the same seed before each sampled run, and `repetition_penalty=1.0`. A **distinct-2** score (unique bigrams ÷ total bigrams) is added as a simple diversity measure.
''')

code(r'''
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
_ = generate(base_model, "Hello", gen_config(max_new_tokens=8))

STRATEGIES = {
    "Greedy":        gen_config(),
    "Beam Search":   gen_config(num_beams=4, early_stopping=True),
    "Top-K":         gen_config(do_sample=True, top_k=50, temperature=1.0),
    "Top-P":         gen_config(do_sample=True, top_p=0.9, top_k=0, temperature=1.0),
    "Temp 0.3":      gen_config(do_sample=True, temperature=0.3, top_k=0, top_p=1.0),
    "Temp 0.7":      gen_config(do_sample=True, temperature=0.7, top_k=0, top_p=1.0),
    "Temp 1.3":      gen_config(do_sample=True, temperature=1.3, top_k=0, top_p=1.0),
}

def distinct_2(text):
    w = text.split()
    bigrams = list(zip(w, w[1:]))
    return len(set(bigrams)) / max(1, len(bigrams))

decode_rows = []
for name, cfg in STRATEGIES.items():
    for i, p in enumerate(EVAL_PROMPTS, 1):
        r = generate(base_model, p, cfg)
        decode_rows.append({"strategy": name, "prompt_id": i, "text": r["text"], "new_tokens": r["new_tokens"],
                            "seconds": round(r["seconds"], 2), "tok_per_s": round(r["tok_per_s"], 1),
                            "distinct_2": round(distinct_2(r["text"]), 3)})
decode_df = pd.DataFrame(decode_rows)
decode_df.to_csv("results/decoding_strategies.csv", index=False)
''')

code(r'''
# Output comparison table (one row per prompt, one column per strategy)
table = decode_df.pivot(index="prompt_id", columns="strategy", values="text")[list(STRATEGIES)]
table.index = [f"Domain Prompt {i}" for i in table.index]
display(table.style.set_properties(**{"white-space": "pre-wrap", "text-align": "left", "vertical-align": "top",
                                      "font-size": "11px"}))
''')

code(r'''
speed = (decode_df.groupby("strategy", sort=False)
         .agg(mean_tok_per_s=("tok_per_s", "mean"), mean_seconds=("seconds", "mean"),
              mean_new_tokens=("new_tokens", "mean"), mean_distinct_2=("distinct_2", "mean"))
         .round(3).loc[list(STRATEGIES)])
speed
''')

md(YOUR_TURN + r'''
> **100-word analysis:** which strategy would you deploy for an IT helpdesk bot, and why? Cite specific cells from the table: e.g. did Temp 1.3 or Top-K invent wrong commands or flags? Did greedy or beam give the same correct steps every time? Was beam slower (see `mean_tok_per_s`) or more repetitive? (For a factual, command-heavy domain, greedy or low temperature is usually the answer, but justify it with *your* outputs.)
''')

# ---------------------------------------------------------------- Part C Step 2
md(r'''
## Step 2: Speculative Decoding

- **Target:** Qwen2.5-1.5B-Instruct (bf16). **Draft:** Qwen2.5-0.5B-Instruct (bf16). They share the tokenizer and vocabulary, so the draft's guesses can be checked directly.
- How it works: the draft proposes several tokens, and the target verifies them all in **one** forward pass, keeping the longest correct prefix. With greedy decoding the output should be **identical** to target-only greedy, so only speed should change.
- Both models are on the GPU at the same time; the combined peak VRAM is reported.
- Benchmarked with greedy decoding on the 3 Step 1 prompts, against target-only greedy.
''')

code(r'''
draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=torch.bfloat16, device_map="cuda").eval()
_ = generate(base_model, "Hello", gen_config(max_new_tokens=8), assistant_model=draft_model)  # warm-up
print(f"VRAM with target + draft loaded: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

spec_rows = []
for i, p in enumerate(EVAL_PROMPTS, 1):
    plain = generate(base_model, p, gen_config())
    spec = generate(base_model, p, gen_config(), assistant_model=draft_model)
    spec_rows.append({"prompt_id": i,
                      "target_only_tok_s": round(plain["tok_per_s"], 1), "speculative_tok_s": round(spec["tok_per_s"], 1),
                      "target_only_s": round(plain["seconds"], 2), "speculative_s": round(spec["seconds"], 2),
                      "speedup": round(plain["seconds"] / spec["seconds"], 2),
                      "identical_output": plain["text"] == spec["text"],
                      "speculative_text": spec["text"]})
spec_df = pd.DataFrame(spec_rows)
spec_df.to_csv("results/speculative_decoding.csv", index=False)
display(spec_df.drop(columns="speculative_text"))
print(f"Mean speedup: {spec_df.speedup.mean():.2f}x")
''')

md(YOUR_TURN + r'''
>
> - What speedup did you get? Speculative decoding helps most when the target is much bigger than the draft (e.g. 7B vs 0.5B). Here the ratio is only 3×, and at batch size 1 on a T4 a 1.5B model is already fast, so the draft's own cost and the rejected guesses can eat most of the gain. Explain your number in those terms.
> - Were the outputs identical to target-only greedy? Why should they be?
> - Which prompts sped up more? (Hint: predictable text like command syntax gives higher draft acceptance.)
''')

# ---------------------------------------------------------------- Part C Step 3
md(r'''
## Step 3: 4-bit Quantization & Production Cost

All three configurations are benchmarked on the **same 10 domain prompts** with the decoding strategy chosen in Step 1 (`BEST_STRATEGY` below; change it if your analysis picked something else). Each configuration is loaded fresh, the peak-VRAM counter is reset, and throughput = total new tokens ÷ total generation time.

**Cost / 1M tokens = (1,000,000 ÷ throughput) ÷ 3600 × hourly rate** (₹3.50/hr on a T4).
''')

code(r'''
BEST_STRATEGY = "Greedy"
best_cfg = STRATEGIES[BEST_STRATEGY]

def benchmark(model, label, assistant_model=None):
    _ = generate(model, "Hello", gen_config(max_new_tokens=8), assistant_model=assistant_model)
    torch.cuda.reset_peak_memory_stats()
    outs, toks, secs = [], 0, 0.0
    for p in BENCH_PROMPTS:
        r = generate(model, p, best_cfg, assistant_model=assistant_model)
        outs.append(r["text"]); toks += r["new_tokens"]; secs += r["seconds"]
    tps = toks / secs
    return {"Configuration": label, "Peak VRAM (GB)": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "Throughput (tok/s)": round(tps, 2),
            "Cost / 1M tokens (₹)": round((1_000_000 / tps) / 3600 * HOURLY_RATE_INR, 2),
            "_outputs": outs}

results = []
# 1) bf16 baseline. Free every model still in memory so only this one counts towards its VRAM.
for _name in ["draft_model", "base_model", "q4", "m", "ft_q4"]:
    globals().pop(_name, None)
cleanup()
m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
results.append(benchmark(m, "bfloat16 (Part A baseline)")); del m; cleanup()

# 2) 4-bit NF4
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
q4 = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_cfg, device_map="cuda").eval()
results.append(benchmark(q4, "4-bit NF4 quantized"))

# 3) 4-bit target + bf16 draft (speculative decoding)
draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_ID, dtype=torch.bfloat16, device_map="cuda").eval()
results.append(benchmark(q4, "4-bit + Speculative Decoding", assistant_model=draft_model))

cost_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_outputs"} for r in results])
cost_df.to_csv("results/quantization_cost.csv", index=False)
print(cost_df.to_string(index=False))
''')

code(r'''
# Quality check: how often do the 4-bit outputs match the bf16 outputs exactly (greedy => deterministic)?
ref = results[0]["_outputs"]
for r in results[1:]:
    same = sum(a == b for a, b in zip(ref, r["_outputs"]))
    print(f"{r['Configuration']}: {same}/10 outputs identical to bf16")

i = next((k for k, (a, b) in enumerate(zip(ref, results[1]["_outputs"])) if a != b), 0)
display(Markdown(f"**Example, prompt:** {BENCH_PROMPTS[i]}\n\n| bf16 | 4-bit NF4 |\n|---|---|\n"
                 f"| {md_cell(ref[i])} | {md_cell(results[1]['_outputs'][i])} |"))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
for a, col in zip(ax, ["Peak VRAM (GB)", "Throughput (tok/s)", "Cost / 1M tokens (₹)"]):
    a.bar(range(3), cost_df[col], color=["#4C72B0", "#DD8452", "#55A868"])
    a.set_xticks(range(3), ["bf16", "4-bit", "4-bit+spec"]); a.set_title(col)
plt.tight_layout(); plt.show()
''')

md(YOUR_TURN + r'''
> **2–3 sentence recommendation:** which configuration would you deploy, quoting the measured VRAM, throughput and ₹/1M tokens?
>
> Points to consider: bitsandbytes 4-bit cuts VRAM sharply, but at batch size 1 it is often *slower* than bf16 because weights are de-quantized on every forward pass, so the cheapest ₹/1M is not always the smallest model. VRAM savings matter when you want to serve a bigger model or more concurrent users on the same GPU. Also mention the quality trade-off from the identical-output check above.
''')

# ---------------------------------------------------------------- Optional
md(r'''
## Optional Extension (no marks): fine-tuned adapter + 4-bit + speculative decoding
The realistic production stack. Note that the draft model is *not* fine-tuned, so its guesses may be accepted less often against the adapted target.
''')

code(r'''
ft_q4 = PeftModel.from_pretrained(q4, "outputs/adapter_b").eval()
ext = benchmark(ft_q4, "Adapter B + 4-bit + Speculative", assistant_model=draft_model)
ext_df = pd.concat([cost_df, pd.DataFrame([{k: v for k, v in ext.items() if k != "_outputs"}])], ignore_index=True)
ext_df.to_csv("results/optional_extension.csv", index=False)
print(ext_df.to_string(index=False))
''')

# ---------------------------------------------------------------- Wrap-up
md(r'''
---
## Submission checklist
1. This notebook with outputs (`notebook.ipynb`): *File → Download → .ipynb*
2. HTML export: run `jupyter nbconvert --to html notebook.ipynb` locally (or in Colab after uploading the .ipynb to the working directory)
3. `instruction_dataset.jsonl`
4. `domain_corpus/*.txt`

All result tables are also saved as CSVs in `results/`.
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
               "language_info": {"name": "python"}, "accelerator": "GPU",
               "colab": {"provenance": [], "gpuType": "T4"}}
nbf.write(nb, ROOT / "notebook_template.ipynb")
print(f"Wrote notebook_template.ipynb with {len(cells)} cells")
