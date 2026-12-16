# Instruction-pair generation: exact prompt template

The pairs in `instruction_dataset.jsonl` were generated synthetically with an external LLM
(Claude, Anthropic) and then checked by hand. For each topic, a passage of about 900 characters was
retrieved from the cleaned corpus by keyword search (`domain_corpus/*.txt`), and the
template below was applied to that passage.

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

Post-processing: `scripts/validate_dataset.py` enforces a minimum of 30 words per response,
no duplicate instructions, no 3-word question template above 20% of rows, and coverage of
every source document. It then makes the 80/20 split with seed 42.
