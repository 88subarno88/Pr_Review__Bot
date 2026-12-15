# Legacy results (v1, June 2026)

**Don't quote these numbers.** They are kept as a record of what was wrong with
the first evaluation, and will be replaced by a new baseline.

| File | What it is |
|---|---|
| `comparison.md`, `eval_scores.json` | The published v1 results, unchanged |
| `preds_cache.json` | The base and tuned predictions and judge scores behind them, restored from commit `890549e` |

The base and tuned ROUGE-L, BLEU and judge scores can be recomputed exactly from
`preds_cache.json`. The Gemini row can't: no Gemini predictions were committed.

## What's wrong with them

1. **The tuned model often copies the diff instead of reviewing it.** 68 of its
   142 outputs repeat 8 or more consecutive words from the input diff. The base
   model does this in 5, the human comments in 2.

   **Cause (found in S3): the tuned model was served without its chat template.**
   Its Modelfile had no `TEMPLATE`, and Ollama evidently passed the bare text to the model,
   which continued the diff. Re-running the same GGUF that way reproduces the June
   numbers (66–73 copies, ROUGE-L 0.088–0.095, BLEU 2.6–2.9, 2–3 empty outputs);
   with the template it copies in 1–2 of 142. The base model came from Ollama's
   library with its template, so the comparison was unfair to the tuned model.
   Details: [`../s3_copy_check/`](../s3_copy_check/README.md).
2. **The BLEU gain comes mostly from those copies** (so it is an artefact of the
   missing template, not of training). Base → tuned BLEU is
   1.19 → 2.67 on the 68 rows where the tuned model copied, and 1.62 → 1.99 on
   the other 74. It isn't evidence that the model learned the reviewers' wording.
3. **The judge doesn't penalise copying.** Of the 20 judged tuned outputs, the 11
   copies average 3.2 and the 9 others 2.6. The judge (`qwen2.5:7b`) is from the
   same model family as the models it scores.
4. **Train and test overlap.** 23 of 142 test hunks are a prefix or an extension
   of a training hunk: the same hunk, commented on at a different line. The split
   was random by row, not by pull request.
5. **The tuned model was tested with a prompt it wasn't trained on.** The training
   prompt in `src/config.py` differs from the one in `src/evaluate.py`.
6. **The rows aren't comparable.** Base and tuned ROUGE/BLEU cover 142 rows,
   Gemini's cover 20. The judge scores cover 20 rows, though the committed script
   says 60.
7. **The Gemini row can't be traced.** Besides the missing predictions, the
   committed script names `gemini-2.0-flash` while the README said
   `gemini-2.5-flash`. Google lists 2.0 Flash as shut down from 1 June 2026,
   before the script was committed.
8. **Failed calls count as bad reviews.** An empty answer gets a judge score of 1.
9. **Latency isn't real.** `0.0s` is the time to read the cache.

"Copies" means a run of 8+ consecutive word tokens (`\w+`, lowercased) that also
appears in the input diff.
