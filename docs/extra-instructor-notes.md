# Extra instructor notes (on top of the assignment PDF)

- At least **300 pages** of PDF must be used to build the dataset.
- `instruction_dataset.jsonl`: at least **40–50 good-quality pairs**.
- Spot-check 10–15 random pairs. Each response should be a short answer in your own words, not copied text.
- Questions should cover different types (factual, procedural, comparative) and come from **all** source documents.
- If you use an LLM to generate pairs, add this to the prompt:
  *"Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim."*
- Add a minimum response-length filter (**≥ 30 words**) and flag any single question template that appears more than **20%** of the time.
- Avoid repetitive templates, where 2–3 question phrasings repeat across hundreds of pairs.
- AI help is allowed, but submitting AI-generated work as-is loses marks. The work must show your own understanding.
