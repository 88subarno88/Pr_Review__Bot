# Fine-tuning ablations (S18)

One factor changed at a time from a reference recipe, each arm trained once
for 1 epoch on a Kaggle T4 (QLoRA, `finetune/src/arms.py`), then reviewed the
241-case seeded-bug suite three times. Findings were labelled by
`ollama:qwen2.5:7b` and matched to the seeded bugs, as for every other system
(`eval/README.md`). Intervals are 95% bootstrap intervals over cases; Δ columns
are paired on the same cases.

Each arm is its LoRA adapter on the same Q4_K_M base GGUF that Ollama serves,
run by llama.cpp's `llama-server` (Ollama no longer loads adapters). The
`untuned` rows are that base model on the same server with no adapter.

## Results

| Arm | Changes | Steps | Val loss | Recall | Precision | F1 | FP / PR |
|---|---|---|---|---|---|---|---|
| ref | reference: 3B, rank 16, all linear layers, all data, 1 epoch | 1244 | 2.459 | 0.34 [0.30, 0.40] | 0.76 [0.70, 0.82] | 0.47 [0.42, 0.53] | 0.08 [0.04, 0.13] |
| r8 | rank 8 | 1244 | 2.468 | 0.33 [0.28, 0.38] | 0.74 [0.67, 0.80] | 0.45 [0.39, 0.51] | 0.09 [0.04, 0.13] |
| r32 | rank 32 | 1244 | 2.453 | 0.30 [0.25, 0.35] | 0.76 [0.69, 0.83] | 0.43 [0.37, 0.49] | 0.05 [0.01, 0.10] |
| attention | attention layers only | 1244 | 2.496 | 0.32 [0.27, 0.37] | 0.72 [0.65, 0.78] | 0.44 [0.39, 0.50] | 0.07 [0.03, 0.11] |
| data-actionable | bug, security, performance, design comments only | 445 | 2.527 | 0.40 [0.34, 0.45] | 0.72 [0.66, 0.79] | 0.51 [0.45, 0.57] | 0.12 [0.06, 0.19] |
| data-changed | comments the author acted on only | 719 | 2.486 | 0.32 [0.27, 0.38] | 0.74 [0.68, 0.80] | 0.45 [0.39, 0.51] | 0.08 [0.04, 0.12] |
| size-25 | 25% of the data | 311 | 2.525 | 0.29 [0.24, 0.35] | 0.81 [0.74, 0.88] | 0.43 [0.37, 0.49] | 0.06 [0.02, 0.12] |
| size-50 | 50% of the data | 622 | 2.491 | 0.28 [0.23, 0.32] | 0.80 [0.73, 0.87] | 0.41 [0.35, 0.47] | 0.06 [0.03, 0.10] |
| base-1.5b | 1.5B base model | 1244 | 2.554 | 0.31 [0.26, 0.36] | 0.76 [0.69, 0.83] | 0.44 [0.38, 0.50] | 0.08 [0.03, 0.14] |
| base-7b | 7B base model | 1244 | 2.354 | 0.27 [0.23, 0.32] | 0.79 [0.72, 0.85] | 0.40 [0.34, 0.47] | 0.04 [0.02, 0.08] |
| untuned 1.5b | base model, no adapter | – | – | 0.57 [0.51, 0.63] | 0.86 [0.80, 0.91] | 0.68 [0.63, 0.74] | 0.01 [0.00, 0.03] |
| untuned 3b | base model, no adapter | – | – | 0.67 [0.62, 0.73] | 0.89 [0.85, 0.93] | 0.77 [0.72, 0.81] | 0.07 [0.01, 0.13] |
| untuned 7b | base model, no adapter | – | – | 0.75 [0.69, 0.81] | 0.91 [0.86, 0.95] | 0.82 [0.77, 0.87] | 0.00 [0.00, 0.00] |

### Each arm against `ref` (arm minus ref)

| Arm | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| r8 | -0.02 [-0.06, 0.02], p 0.424 | -0.02 [-0.07, 0.02], p 0.374 | 0.01 [-0.05, 0.06], p 0.946 |
| r32 | -0.05 [-0.09, -0.00], p 0.038 | -0.05 [-0.09, 0.00], p 0.064 | -0.03 [-0.08, 0.01], p 0.134 |
| attention | -0.02 [-0.07, 0.02], p 0.366 | -0.03 [-0.08, 0.02], p 0.234 | -0.01 [-0.06, 0.04], p 0.650 |
| data-actionable | 0.05 [0.01, 0.10], p 0.026 | 0.04 [-0.01, 0.09], p 0.130 | 0.04 [-0.02, 0.10], p 0.274 |
| data-changed | -0.02 [-0.07, 0.02], p 0.428 | -0.02 [-0.07, 0.03], p 0.394 | -0.01 [-0.07, 0.06], p 0.942 |
| size-25 | -0.05 [-0.09, -0.00], p 0.036 | -0.04 [-0.09, 0.01], p 0.128 | -0.02 [-0.08, 0.04], p 0.510 |
| size-50 | -0.07 [-0.12, -0.02], p 0.010 | -0.06 [-0.12, -0.01], p 0.022 | -0.02 [-0.06, 0.02], p 0.394 |

### What fine-tuning adds at each size (arm minus untuned base)

| Arm | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| base-1.5b (1.5b) | -0.26 [-0.31, -0.20], p <0.001 | -0.24 [-0.30, -0.19], p <0.001 | 0.07 [0.01, 0.13], p 0.010 |
| ref (3b) | -0.33 [-0.39, -0.27], p <0.001 | -0.29 [-0.35, -0.24], p <0.001 | 0.01 [-0.04, 0.07], p 0.708 |
| base-7b (7b) | -0.48 [-0.55, -0.42], p <0.001 | -0.42 [-0.48, -0.36], p <0.001 | 0.04 [0.02, 0.08], p <0.001 |

### Epochs: v1.1 (2 epochs) against ref (1 epoch)

v1.1 is the same recipe trained for 2 epochs, merged and served by Ollama, so
this difference also includes the server and merging; read it with that in mind.

|  | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| v1.1 minus ref | 0.05 [0.01, 0.10], p 0.016 | 0.05 [0.01, 0.11], p 0.026 | -0.01 [-0.06, 0.03], p 0.842 |

### Quantization: the 3B base at Q4_K_M and Q8_0

The same `ref` adapter (and no adapter) on Ollama's Q4_K_M and Q8_0 GGUFs of
Qwen2.5-Coder-3B-Instruct. fp16 (about 6.2 GB) does not fit in this GPU's 6 GB,
so it is left out. Latency is per hunk on the RTX 4050 Laptop GPU.

| Base | Adapter | Recall | F1 | FP / PR | Latency p50 / p95 | Tokens / s | GPU memory |
|---|---|---|---|---|---|---|---|
| Q4_K_M | untuned | 0.67 [0.62, 0.73] | 0.77 [0.72, 0.81] | 0.07 [0.01, 0.13] | 0.39 / 0.84 s | 74 | 2,637 MiB |
| Q4_K_M | ref | 0.34 [0.30, 0.40] | 0.47 [0.42, 0.53] | 0.08 [0.04, 0.13] | 0.70 / 1.25 s | 60 | 2,637 MiB |
| Q8_0 | untuned | 0.66 [0.61, 0.72] | 0.75 [0.71, 0.80] | 0.04 [0.01, 0.08] | 0.53 / 1.22 s | 49 | 3,929 MiB |
| Q8_0 | ref | 0.37 [0.32, 0.43] | 0.50 [0.44, 0.56] | 0.06 [0.03, 0.10] | 0.93 / 1.87 s | 43 | 3,929 MiB |

Q8_0 minus Q4_K_M on the same cases:

| Adapter | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| untuned | -0.01 [-0.05, 0.03], p 0.632 | -0.01 [-0.04, 0.02], p 0.508 | -0.03 [-0.09, 0.03], p 0.464 |
| ref | 0.02 [-0.02, 0.07], p 0.284 | 0.02 [-0.02, 0.07], p 0.386 | -0.02 [-0.06, 0.03], p 0.486 |

## Data size

![Recall and F1 against the share of the training data](ablations.svg)

## What it shows

1. **No arm beats its untuned base model on the seeded bugs.** Fine-tuning cuts
   recall by 0.26 to 0.48 at every size, as the S8 baseline found for v1 and v1.1:
   the model learns to write like a human reviewer (questions, style, nits), not
   to point at bugs. The suite rewards the second.
2. **A bigger base model loses more.** Untuned F1 rises from 0.68 (1.5B) to 0.82
   (7B), but after tuning the 7B scores lowest of the three sizes (0.40), although
   it has the lowest validation loss (2.354). Lower loss means closer imitation
   of the human comments, which moves it further from bug-finding.
3. **What the model is trained on matters more than how.** Training only on
   actionable comments (bug, security, performance, design) is the one change
   that raises recall over `ref` (+0.05, p 0.03), on a third of the steps.
   Rank 8, 16 or 32 and attention-only layers are within noise of each other
   (rank 32 is slightly worse on recall, p 0.04).
4. **More data does not help here.** Recall at 25%, 50% and 100% of the data
   is 0.29, 0.28 and 0.34, while validation loss falls steadily (2.525, 2.491,
   2.459). A second epoch (v1.1) adds about 0.05 recall, with the caveat below.
5. **Q8_0 buys nothing measurable over Q4_K_M.** Recall and F1 move by 0.01 to
   0.02 either way (p 0.28 to 0.63), while Q8_0 needs about 1.3 GB more GPU memory
   and is about 30% slower per hunk. Q4_K_M stays the serving format.

So for a bug-finding bot, the untuned base model (or a larger one) is the better
choice than any of these fine-tunes, and a fine-tune worth trying next would be
on actionable comments only, judged on both suites.

## Limits

- Only the seeded-bug suite was run. Fine-tuning targets the human-comment style
  that the real-comment suite measures; the arms were not judged there.
- Each arm was trained once (one seed), so differences between arms include
  training noise that the intervals, which resample cases, do not capture.
- The arms run as adapters on a Q4_K_M base; v1.1 was merged first, then
  quantized. Both are 4-bit, but not identical.
- The filtered arms (actionable, changed) and the smaller sizes trained for fewer
  steps, so their losses are not comparable with the full arms step for step.

## Reproduce

1. Train: `finetune/S18_kaggle.ipynb` (all arms in one Kaggle run) uploads each
   adapter to the Hub; `finetune/results/s18/` keeps each arm's config and log.
2. Convert each adapter with llama.cpp: `convert_lora_to_gguf.py --base-model-id
   unsloth/Qwen2.5-Coder-<size>-Instruct --outtype f16 --outfile
   finetune/gguf/s18/<arm>.lora.gguf <adapter dir>`.
3. For each size, `finetune/serve_arms.sh <size>` (for the quantization arm,
   `finetune/serve_arms.sh 3b qwen2.5-coder:3b-instruct-q8_0`), then
   `python -m eval.baseline generate --suites seeded --systems s18-none-<size> s18-<arm> ...`.
4. Stop the server, label and score the runs with `ollama:qwen2.5:7b`, and run
   `python -m eval.ablations`.
