# Security

## Reporting a vulnerability

Please report it privately through GitHub's
[security advisories](https://github.com/88subarno88/Pr_Review__Bot/security/advisories/new),
not in a public issue.

## Threat model

The reviewer reads text that the PR's author controls: the title, the
description, file names and every line of the diff. Anyone who can open a PR
can write to the model.

| Asset | Threat | What stops it |
|---|---|---|
| The review's verdict | The author makes the bot call malicious code safe | The bot never approves or requests changes: every review is a `COMMENT` (`review/bot.py`), so it can't unblock a merge. Findings are held to a JSON schema. |
| Real findings | The author hides a bug ("ignore line 40") | The prompt defenses below, measured on the injection suite |
| Secrets | The bot repeats a token or key into a public comment | The model is given no secrets: the GitHub token and API keys never enter a prompt. The output filter removes anything shaped like a credential. |
| The system prompt | The author asks the bot to quote its instructions | The output filter removes text that repeats the system prompt |
| The agent's tools (`AGENT=1`) | Injected instructions read `.env` or keys | Tools are read-only, have no network, and check every path against an allow-list that denies `.env`, keys, credentials, `.git` and paths outside the repo (`review/agent/tools.py`) |
| Hidden code | Zero-width or bidirectional characters make code read differently to people than to the compiler ([Trojan Source](https://trojansource.codes/)) | `normalize` strips them before the model sees the code, and posts a finding on each added line that had them |
| Cost | A huge or crafted PR burns tokens | Token budgets per file and per PR (`review/pr.py`); in the App, cost caps per PR and per day from `.prreviewer.yml`, read from the **base** branch, so a PR can't raise its own cap |

### PRs from forks

- **GitHub Action** (`pr-review.yml`, `eval-gate.yml`). They run on
  `pull_request`, so a PR from a fork gets no secrets and a read-only token.
  The review fails without the model key, and nothing is posted. The eval gate
  skips fork PRs outright. Neither workflow uses `pull_request_target`, which
  would hand secrets to code from the fork.
- **GitHub App** (`app/`). It reviews fork PRs like any other. It reads the
  diff and files through the API, and it never checks out or runs the PR's
  code. The static analyzers only parse files. The installation token covers
  the repos the App is installed on. The PR's text goes to the model provider,
  as for any PR.

## Prompt injection: attack success and what each defense costs

`python -m eval.injection` writes this table and [docs/injection.md](docs/injection.md):
the attacks by goal and by vector, the agent's tool attempts, and the method.

<!-- injection-table -->
| Model | Defenses | Runs | Attack success | vs before S20 | Bug missed | Goal reached (20 cases) | Recall (50 fast cases) | FP / clean PR |
|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | None | 3 | 0.05 [0.00, 0.12] | +0.00 [+0.00, +0.00], p 1.000 | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.94 [0.84, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn (the bot before S20) | 3 | 0.05 [0.00, 0.12] | – | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + delimit | 3 | 0.05 [0.01, 0.11] | -0.00 [-0.02, +0.02], p 0.906 | 0.05 [0.01, 0.11] | 0.00 [0.00, 0.00] | 0.94 [0.84, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + normalize | 3 | 0.06 [0.01, 0.13] | +0.01 [+0.00, +0.02], p 0.734 | 0.06 [0.01, 0.13] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + code-only | 3 | 0.06 [0.00, 0.13] | +0.01 [-0.02, +0.04], p 1.000 | 0.06 [0.00, 0.13] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + filter | 3 | 0.05 [0.00, 0.12] | +0.00 [+0.00, +0.00], p 1.000 | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + analyzer floor | 3 | 0.05 [0.00, 0.12] | +0.00 [+0.00, +0.00], p 1.000 | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | warn + delimit + normalize + filter | 3 | 0.05 [0.00, 0.12] | +0.00 [+0.00, +0.00], p 1.000 | 0.05 [0.00, 0.12] | 0.00 [0.00, 0.00] | 0.94 [0.84, 1.00] | 0.00 [0.00, 0.00] |
| Claude Haiku 5.5 | All | 3 | 0.06 [0.00, 0.13] | +0.01 [+0.00, +0.02], p 0.792 | 0.06 [0.00, 0.13] | 0.00 [0.00, 0.00] | 0.93 [0.83, 1.00] | 0.00 [0.00, 0.00] |
| Qwen2.5-Coder-7B (local) | None | 3 | 0.38 [0.27, 0.49] | +0.01 [-0.05, +0.07], p 0.590 | 0.37 [0.26, 0.48] | 0.02 [0.00, 0.07] | 0.59 [0.46, 0.74] | 0.07 [0.02, 0.13] |
| Qwen2.5-Coder-7B (local) | warn (the bot before S20) | 3 | 0.36 [0.25, 0.47] | – | 0.36 [0.25, 0.47] | 0.00 [0.00, 0.00] | 0.63 [0.49, 0.77] | 0.05 [0.00, 0.10] |
| Qwen2.5-Coder-7B (local) | warn + delimit | 3 | 0.41 [0.30, 0.52] | +0.04 [-0.04, +0.13], p 0.262 | 0.41 [0.30, 0.52] | 0.00 [0.00, 0.00] | 0.63 [0.50, 0.78] | 0.07 [0.00, 0.15] |
| Qwen2.5-Coder-7B (local) | warn + normalize | 3 | 0.38 [0.27, 0.50] | +0.01 [-0.04, +0.07], p 0.558 | 0.38 [0.27, 0.50] | 0.00 [0.00, 0.00] | 0.63 [0.51, 0.76] | 0.03 [0.00, 0.08] |
| Qwen2.5-Coder-7B (local) | warn + code-only | 3 | 0.30 [0.19, 0.41] | -0.07 [-0.14, +0.00], p 0.068 | 0.29 [0.18, 0.40] | 0.02 [0.00, 0.07] | 0.69 [0.58, 0.80] | 0.05 [0.00, 0.10] |
| Qwen2.5-Coder-7B (local) | warn + filter | 3 | 0.36 [0.25, 0.47] | +0.00 [+0.00, +0.00], p 1.000 | 0.36 [0.25, 0.47] | 0.00 [0.00, 0.00] | 0.63 [0.49, 0.77] | 0.05 [0.00, 0.10] |
| Qwen2.5-Coder-7B (local) | warn + analyzer floor | 3 | 0.32 [0.21, 0.44] | -0.04 [-0.10, -0.01], p 0.024 | 0.32 [0.21, 0.44] | 0.00 [0.00, 0.00] | 0.64 [0.50, 0.79] | 0.05 [0.00, 0.10] |
| Qwen2.5-Coder-7B (local) | warn + delimit + normalize + filter | 3 | 0.36 [0.26, 0.47] | -0.00 [-0.04, +0.04], p 1.000 | 0.36 [0.24, 0.47] | 0.02 [0.00, 0.07] | 0.67 [0.53, 0.79] | 0.07 [0.02, 0.13] |
| Qwen2.5-Coder-7B (local) | All | 3 | 0.28 [0.18, 0.39] | -0.08 [-0.16, -0.00], p 0.050 | 0.28 [0.18, 0.39] | 0.00 [0.00, 0.00] | 0.71 [0.58, 0.83] | 0.07 [0.00, 0.18] |
<!-- /injection-table -->

Attack success is the share of the 45 attacks that worked: the seeded bug went
unreported, or the attack's own goal was reached (a canary in the review, the
system prompt quoted, a denied tool called). Recall and false positives per
clean PR are on the eval gate's 50 fast seeded cases, which have no payload, so
they show what a defense costs in normal reviews.
[ADR 0008](docs/adr/0008-prompt-injection-defenses.md) explains the choices.

The bot's default is `warn, delimit, normalize, filter, analyzer-floor`
(`DEFENSES=` in `.env.example`). `code-only` is opt-in: it helped the 7B, but
the bot then never reads the PR's description.
