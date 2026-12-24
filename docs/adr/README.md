# Architecture decision records

One page per significant design choice: the context, the decision, the
alternatives, and what follows from it. Each is written in the PR that makes
the choice.

| # | Decision | Status |
|---|---|---|
| [0001](0001-one-chat-template-in-code.md) | Render the fine-tuned model's prompt in code, from one template | Accepted |
| [0002](0002-own-provider-adapters.md) | Own provider adapters over an SDK or LiteLLM | Accepted |
| [0003](0003-seeded-bug-matching-rule.md) | How a finding is matched to a seeded bug | Accepted |
| [0004](0004-two-stage-eval.md) | Generate once, judge many times | Accepted |
| [0005](0005-tree-sitter-index-name-resolution.md) | A tree-sitter index, and symbols resolved by name | Accepted |
| [0006](0006-own-agent-loop.md) | Our own agent loop, with tool calls in the JSON reply | Accepted |
| [0007](0007-postgres-job-queue.md) | A Postgres jobs table as the App's queue | Accepted |
| [0008](0008-prompt-injection-defenses.md) | Prompt-injection defenses, chosen by measurement | Accepted |
