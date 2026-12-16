# Copy check (S3, 2026-12-16)

Why did v1's tuned model copy the diff in 68 of 142 test outputs? Each model
reviewed the 142 test hunks three ways, with two seeds:

- **legacy**: the eval's old system prompt, with Ollama applying the chat template
  embedded in the GGUF (what Ollama 0.40 does).
- **untemplated**: the same user text with no chat template at all.
- **parity**: the raw training prompt from `review/prompting.py`.

Same generation settings throughout (`temperature` 0.2, `num_predict` 100,
`repeat_penalty` 1.2). "Copies" means 8+ consecutive word tokens from the diff.

| Outputs that copy the diff (of 142), seed 1 / 2 | legacy | untemplated | parity |
|---|---|---|---|
| base (`qwen2.5-coder:3b`) | 6 / 6 | 64 / 88 | 3 / 3 |
| tuned (`pr-reviewer`, v1 GGUF) | 1 / 1 | 73 / 66 | 2 / 2 |

The untemplated run reproduces the June v1 numbers for the tuned model:

| Tuned model | copied | ROUGE-L | BLEU | empty outputs |
|---|---|---|---|---|
| June v1 eval | 68 | 0.090 | 2.38 | 3 |
| untemplated, seed 1 / 2 | 73 / 66 | 0.095 / 0.088 | 2.91 / 2.60 | 3 / 2 |
| parity, seed 1 / 2 | 2 / 2 | 0.110 / 0.108 | 1.97 / 2.21 | 0 / 0 |

**Conclusion.** The copying came from serving the tuned model without its chat
template, not from training: with the template it copies in 1–2 of 142, and even
the untuned base model copies heavily without one. In June the tuned model's
Modelfile had no `TEMPLATE`, and the Ollama of the time evidently didn't take the
one embedded in the GGUF; the base model came from Ollama's library with its
template. So the v1 comparison was unfair to the tuned model.

The training/serving prompt mismatch doesn't cause copying (legacy vs parity),
and there is no sign of the loss having been computed on the diff. `train.py`
masks it anyway.

These ROUGE/BLEU numbers are not a result: the test set still overlaps training
data, and the metrics are weak. The new baseline comes in S8.

Reproduce (needs both models in Ollama):

```bash
cd finetune && python src/copy_check.py --seeds 1 2
```

Files: `<model>_<mode>_seed<n>.jsonl` (one cleaned review per test row, in
`data/v1/test.jsonl` order) and `summary.json`.
