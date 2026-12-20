# Judge agreement

Reference labels: Claude Opus 5.5 (eval/labels/opus_v1.jsonl). Cohen's kappa with a 95% bootstrap interval (1,000 resamples), then raw agreement. Singles are good/bad; pairs are A/B/tie, the pair judged in both orders (a disagreement is a tie). Written by `python -m eval.agreement`.

| Judge | Reference shown | Singles κ | Pairs κ | Copies called good |
|---|---|---|---|---|
| ollama:qwen2.5:7b, published S8 verdicts | no | – | 0.26 [0.02, 0.50] · 50% (n=30) | – |
| ollama:qwen2.5:7b | no | -0.07 [-0.24, 0.07] · 26% (n=50) | 0.22 [-0.01, 0.47] · 47% (n=30) | 8 / 9 |
| ollama:qwen2.5:7b | yes | 0.01 [-0.12, 0.15] · 36% (n=50) | 0.18 [-0.02, 0.39] · 40% (n=30) | 7 / 9 |
| claude-code:claude-sonnet-5-5 | no | 0.74 [0.36, 1.00] · 94% (n=50) | 0.50 [0.17, 0.76] · 70% (n=30) | 0 / 9 |
| claude-code:claude-sonnet-5-5 | yes | 0.56 [0.13, 0.86] · 90% (n=50) | 0.32 [0.00, 0.62] · 60% (n=30) | 1 / 9 |
| claude-code:claude-haiku-5-5 | no | 0.26 [-0.02, 0.51] · 72% (n=50) | 0.46 [0.22, 0.70] · 63% (n=30) | 3 / 9 |
| claude-code:claude-haiku-5-5 | yes | 0.36 [0.10, 0.63] · 76% (n=50) | 0.23 [-0.03, 0.53] · 50% (n=30) | 2 / 9 |

Diff-copying comments among the singles: 9; the reference calls 1 of them good.
