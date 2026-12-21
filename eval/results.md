# Eval results

From 64 runs by `python -m eval.compare`. Brackets are 95% bootstrap intervals over cases (1,000 resamples, seed 0). Errors are failed generations, counted and never scored. $ / PR uses eval/prices.json.

### Seeded-bug benchmark

| System | Scored with | Runs | Cases | Recall | Precision | F1 | FP / PR | Comments / clean PR | Errors | $ / PR | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| analyzers | structured | 1 | 241 | 0.47 [0.40, 0.54] | 0.68 [0.59, 0.78] | 0.56 [0.49, 0.62] | 0.04 [0.00, 0.12] | 0.04 [0.00, 0.12] | 0.0% | – | – |
| base-3b | ollama_qwen2.5_7b | 3 | 241 | 0.66 [0.60, 0.72] | 0.88 [0.84, 0.93] | 0.75 [0.71, 0.80] | 0.06 [0.02, 0.12] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.4 / 0.9 s |
| base-3b-3shot | ollama_qwen2.5_7b | 3 | 241 | 0.40 [0.34, 0.45] | 0.87 [0.82, 0.92] | 0.55 [0.49, 0.60] | 0.04 [0.00, 0.10] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.4 / 1.0 s |
| haiku-hunk | ollama_qwen2.5_7b | 3 | 241 | 0.90 [0.86, 0.93] | 0.93 [0.89, 0.96] | 0.91 [0.88, 0.94] | 0.00 [0.00, 0.00] | 1.06 [1.00, 1.13] | 0.0% | $0.0006 | 3.7 / 5.9 s |
| haiku-pr | structured | 3 | 241 | 0.90 [0.86, 0.94] | 0.73 [0.69, 0.77] | 0.81 [0.77, 0.84] | 0.03 [0.00, 0.08] | 0.03 [0.00, 0.08] | 0.0% | $0.0009 | 5.9 / 9.5 s |
| haiku-pr-agent | structured | 3 | 241 | 0.90 [0.86, 0.93] | 0.76 [0.71, 0.80] | 0.82 [0.78, 0.86] | 0.03 [0.00, 0.08] | 0.03 [0.00, 0.08] | 0.0% | $0.0009 | 5.5 / 8.8 s |
| haiku-pr-agent-forced | structured | 3 | 241 | 0.87 [0.82, 0.91] | 0.68 [0.64, 0.73] | 0.77 [0.72, 0.81] | 0.05 [0.01, 0.12] | 0.05 [0.01, 0.12] | 0.3% | $0.0028 | 14.2 / 24.0 s |
| haiku-pr-full | structured | 3 | 241 | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.74] | 0.78 [0.74, 0.81] | 0.05 [0.01, 0.12] | 0.05 [0.01, 0.12] | 0.0% | $0.0017 | 5.7 / 9.1 s |
| haiku-pr-rag | structured | 3 | 241 | 0.89 [0.85, 0.93] | 0.69 [0.65, 0.73] | 0.78 [0.74, 0.81] | 0.06 [0.01, 0.13] | 0.06 [0.01, 0.13] | 0.0% | $0.0011 | 5.8 / 9.6 s |
| haiku-pr-s1 | structured | 3 | 241 | 0.91 [0.87, 0.95] | 0.73 [0.69, 0.78] | 0.81 [0.78, 0.85] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0008 | 5.6 / 9.1 s |
| haiku-pr-sa | structured | 3 | 241 | 0.92 [0.87, 0.95] | 0.73 [0.69, 0.77] | 0.81 [0.78, 0.85] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0009 | 6.1 / 10.3 s |
| haiku-pr-sc | structured | 3 | 241 | 0.91 [0.87, 0.95] | 0.76 [0.72, 0.80] | 0.83 [0.79, 0.86] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0023 | 6.0 / 9.6 s |
| haiku-pr-sc-verify | structured | 3 | 241 | 0.88 [0.84, 0.91] | 0.76 [0.71, 0.80] | 0.81 [0.77, 0.84] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0039 | 10.9 / 16.4 s |
| haiku-pr-verify | structured | 3 | 241 | 0.88 [0.84, 0.92] | 0.73 [0.69, 0.78] | 0.80 [0.76, 0.83] | 0.04 [0.00, 0.10] | 0.04 [0.00, 0.10] | 0.0% | $0.0020 | 10.3 / 15.3 s |
| tuned-v1 | ollama_qwen2.5_7b | 3 | 241 | 0.38 [0.32, 0.43] | 0.73 [0.66, 0.80] | 0.50 [0.44, 0.56] | 0.09 [0.04, 0.13] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.5 / 1.1 s |
| tuned-v1.1 | ollama_qwen2.5_7b | 3 | 241 | 0.40 [0.34, 0.45] | 0.79 [0.73, 0.86] | 0.53 [0.47, 0.58] | 0.08 [0.03, 0.13] | 1.06 [1.00, 1.13] | 0.0% | $0.0000 | 0.5 / 1.1 s |

Run-to-run spread (lowest – highest single run):

| System | Runs | Recall | FP / PR |
|---|---|---|---|
| base-3b (ollama_qwen2.5_7b) | 3 | 0.62 – 0.68 | 0.06 – 0.08 |
| base-3b-3shot (ollama_qwen2.5_7b) | 3 | 0.38 – 0.41 | 0.02 – 0.06 |
| haiku-hunk (ollama_qwen2.5_7b) | 3 | 0.88 – 0.91 | 0.00 – 0.00 |
| haiku-pr (structured) | 3 | 0.89 – 0.92 | 0.02 – 0.04 |
| haiku-pr-agent (structured) | 3 | 0.89 – 0.92 | 0.02 – 0.04 |
| haiku-pr-agent-forced (structured) | 3 | 0.86 – 0.88 | 0.04 – 0.08 |
| haiku-pr-full (structured) | 3 | 0.88 – 0.90 | 0.04 – 0.06 |
| haiku-pr-rag (structured) | 3 | 0.87 – 0.90 | 0.04 – 0.08 |
| haiku-pr-s1 (structured) | 3 | 0.90 – 0.92 | 0.04 – 0.04 |
| haiku-pr-sa (structured) | 3 | 0.91 – 0.92 | 0.02 – 0.06 |
| haiku-pr-sc (structured) | 3 | 0.90 – 0.92 | 0.04 – 0.04 |
| haiku-pr-sc-verify (structured) | 3 | 0.86 – 0.89 | 0.04 – 0.04 |
| haiku-pr-verify (structured) | 3 | 0.87 – 0.89 | 0.04 – 0.04 |
| tuned-v1 (ollama_qwen2.5_7b) | 3 | 0.34 – 0.40 | 0.08 – 0.12 |
| tuned-v1.1 (ollama_qwen2.5_7b) | 3 | 0.33 – 0.46 | 0.04 – 0.10 |

Recall by category (pooled over runs):

| Category | analyzers (structured) | base-3b (ollama_qwen2.5_7b) | base-3b-3shot (ollama_qwen2.5_7b) | haiku-hunk (ollama_qwen2.5_7b) | haiku-pr (structured) | haiku-pr-agent (structured) | haiku-pr-agent-forced (structured) | haiku-pr-full (structured) | haiku-pr-rag (structured) | haiku-pr-s1 (structured) | haiku-pr-sa (structured) | haiku-pr-sc (structured) | haiku-pr-sc-verify (structured) | haiku-pr-verify (structured) | tuned-v1 (ollama_qwen2.5_7b) | tuned-v1.1 (ollama_qwen2.5_7b) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exception_swallow | 1.00 | 0.94 | 0.69 | 1.00 | 0.98 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.78 | 0.78 |
| hardcoded_secret | 0.86 | 0.98 | 0.62 | 1.00 | 0.94 | 0.92 | 0.92 | 0.89 | 0.89 | 0.92 | 0.95 | 0.97 | 0.94 | 0.91 | 0.32 | 0.55 |
| missing_await | 0.00 | 0.65 | 0.31 | 0.96 | 0.96 | 1.00 | 1.00 | 1.00 | 0.90 | 0.96 | 0.98 | 0.98 | 0.88 | 0.86 | 0.35 | 0.35 |
| null_check | 0.00 | 0.26 | 0.20 | 0.87 | 0.83 | 0.87 | 0.76 | 0.81 | 0.83 | 0.85 | 0.85 | 0.85 | 0.81 | 0.83 | 0.09 | 0.11 |
| off_by_one | 0.00 | 0.60 | 0.28 | 0.78 | 0.53 | 0.45 | 0.35 | 0.42 | 0.48 | 0.53 | 0.52 | 0.43 | 0.42 | 0.50 | 0.35 | 0.35 |
| race_condition | 0.00 | 0.19 | 0.21 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.92 | 0.92 | 0.12 | 0.35 |
| resource_leak | 0.67 | 0.67 | 0.24 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 0.94 | 0.31 | 0.31 |
| sql_injection | 0.95 | 0.86 | 0.41 | 0.95 | 0.87 | 0.86 | 0.87 | 0.94 | 0.89 | 0.92 | 0.94 | 0.94 | 0.94 | 0.92 | 0.46 | 0.35 |
| unsafe_deserialization | 1.00 | 0.97 | 0.81 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.97 | 0.84 | 0.62 |
| wrong_operator | 0.00 | 0.30 | 0.09 | 0.47 | 0.95 | 0.95 | 0.88 | 0.91 | 0.95 | 0.93 | 0.95 | 0.96 | 0.96 | 0.93 | 0.05 | 0.16 |

Difference from base-3b on the same cases (paired bootstrap):

| System | Δ Recall | Δ F1 | Δ FP / PR |
|---|---|---|---|
| analyzers (structured) | -0.19 [-0.25, -0.13], p <0.001 | -0.20 [-0.26, -0.14], p <0.001 | -0.03 [-0.11, 0.08], p 0.610 |
| base-3b-3shot (ollama_qwen2.5_7b) | -0.26 [-0.31, -0.21], p <0.001 | -0.21 [-0.26, -0.16], p <0.001 | -0.03 [-0.09, 0.04], p 0.562 |
| haiku-hunk (ollama_qwen2.5_7b) | 0.24 [0.19, 0.29], p <0.001 | 0.16 [0.12, 0.20], p <0.001 | -0.06 [-0.12, -0.02], p 0.002 |
| haiku-pr (structured) | 0.25 [0.18, 0.31], p <0.001 | 0.05 [-0.01, 0.11], p 0.070 | -0.04 [-0.10, 0.03], p 0.268 |
| haiku-pr-agent (structured) | 0.24 [0.18, 0.30], p <0.001 | 0.07 [0.01, 0.13], p 0.020 | -0.03 [-0.10, 0.03], p 0.354 |
| haiku-pr-agent-forced (structured) | 0.21 [0.14, 0.27], p <0.001 | 0.01 [-0.05, 0.07], p 0.740 | -0.01 [-0.08, 0.06], p 0.798 |
| haiku-pr-full (structured) | 0.23 [0.17, 0.29], p <0.001 | 0.03 [-0.04, 0.09], p 0.484 | -0.01 [-0.07, 0.05], p 0.774 |
| haiku-pr-rag (structured) | 0.23 [0.17, 0.30], p <0.001 | 0.02 [-0.04, 0.09], p 0.446 | -0.01 [-0.07, 0.06], p 0.962 |
| haiku-pr-s1 (structured) | 0.25 [0.19, 0.31], p <0.001 | 0.06 [-0.00, 0.11], p 0.060 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-sa (structured) | 0.26 [0.19, 0.31], p <0.001 | 0.06 [0.01, 0.12], p 0.042 | -0.03 [-0.09, 0.04], p 0.524 |
| haiku-pr-sc (structured) | 0.25 [0.19, 0.31], p <0.001 | 0.07 [0.01, 0.13], p 0.018 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-sc-verify (structured) | 0.22 [0.15, 0.28], p <0.001 | 0.06 [0.00, 0.11], p 0.042 | -0.03 [-0.09, 0.04], p 0.490 |
| haiku-pr-verify (structured) | 0.22 [0.16, 0.28], p <0.001 | 0.04 [-0.01, 0.10], p 0.126 | -0.03 [-0.09, 0.04], p 0.490 |
| tuned-v1 (ollama_qwen2.5_7b) | -0.28 [-0.34, -0.23], p <0.001 | -0.26 [-0.31, -0.21], p <0.001 | 0.03 [-0.04, 0.10], p 0.504 |
| tuned-v1.1 (ollama_qwen2.5_7b) | -0.26 [-0.32, -0.20], p <0.001 | -0.23 [-0.28, -0.17], p <0.001 | 0.01 [-0.05, 0.07], p 0.776 |

### Real review comments

| System | Suite | Runs | Cases | No comment | Copies the diff | Errors | $ / PR | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| base-3b | real | 3 | 1134 | 0.0% | 2.2% | 0.0% | $0.0000 | 0.5 / 0.9 s |
| base-3b-3shot | real | 3 | 1134 | 0.0% | 1.3% | 0.0% | $0.0000 | 0.4 / 1.0 s |
| haiku-hunk | real | 3 | 1134 | 0.0% | 6.1% | 0.0% | $0.0007 | 5.0 / 7.0 s |
| haiku-pr | real | 3 | 1134 | 66.2% | 17.0% | 0.0% | $0.0008 | 5.5 / 10.1 s |
| tuned-v1 | real | 3 | 1134 | 0.0% | 1.4% | 0.0% | $0.0000 | 0.5 / 1.0 s |
| tuned-v1.1 | real | 3 | 1134 | 0.0% | 3.1% | 0.0% | $0.0000 | 0.5 / 1.0 s |

Pairwise judge (A against B; win rate counts a tie as half a win):

| A | B | Judge | Sees human comment | Judged | W / T / L | Excluded | A's win rate | Sign test p |
|---|---|---|---|---|---|---|---|---|
| base-3b-3shot `real--base-3b-3shot--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 44 / 212 / 44 | 0 | 0.50 [0.47, 0.53] | 1.000 |
| base-3b-3shot `real--base-3b-3shot--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 117 / 266 / 751 | 0 | 0.22 [0.20, 0.24] | <0.001 |
| haiku-hunk `real--haiku-hunk--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 269 / 30 / 1 | 0 | 0.95 [0.93, 0.96] | <0.001 |
| haiku-hunk `real--haiku-hunk--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 1007 / 98 / 29 | 0 | 0.93 [0.92, 0.94] | <0.001 |
| haiku-pr `real--haiku-pr--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 155 / 132 / 13 | 0 | 0.74 [0.70, 0.77] | <0.001 |
| haiku-pr `real--haiku-pr--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 324 / 64 / 746 | 0 | 0.31 [0.29, 0.34] | <0.001 |
| tuned-v1 `real--tuned-v1--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 86 / 179 / 35 | 0 | 0.58 [0.55, 0.62] | <0.001 |
| tuned-v1 `real--tuned-v1--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 233 / 291 / 610 | 0 | 0.33 [0.31, 0.36] | <0.001 |
| tuned-v1.1 `real--tuned-v1.1--r1` | base-3b `real--base-3b--r1` | claude-code:claude-sonnet-5-5 | no | 300 | 124 / 151 / 25 | 0 | 0.67 [0.63, 0.70] | <0.001 |
| tuned-v1.1 `real--tuned-v1.1--r1` | base-3b `real--base-3b--r1` | ollama:qwen2.5:7b | no | 1134 | 185 / 229 / 720 | 0 | 0.26 [0.24, 0.29] | <0.001 |
