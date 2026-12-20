# 0006. Our own agent loop, with tool calls in the JSON reply

**Status:** Accepted, 2026-12-21 (PR #15).

## Context

S13 lets the reviewer look around the repository before it answers: read a file,
grep, find a name's callers or its definition (the S12 index). It has to:

- work with every backend: Gemini, OpenAI-compatible servers, and Claude
  through `claude -p` (how the eval and the CI gate run Haiku);
- stay inside a step budget and a token budget, and stop with a usable review
  when either runs out;
- log every tool call, so a finding can be traced to what the model read;
- be unable to write, run code, reach the network or read secrets.

`claude -p` takes no custom tools except through an MCP server, and its own
built-in tools are turned off for the eval (`--tools ""`) so they can't read the
user's files.

## Decision

1. **Our own loop** (`review/agent/loop.py`, about 150 lines), not a framework.
   Each step is one model call held to `AGENT_SCHEMA`:
   - the findings so far;
   - up to 3 tool calls;
   - `done`.
2. **Tool calls go in the structured reply**, not the providers' native
   tool-calling APIs. One schema works through every backend's existing JSON
   mode, `claude -p --json-schema` included.
3. **Budgets:**
   - at most 8 replies;
   - at most 80,000 input tokens over the run, counting the prompt about to be
     sent;
   - each tool result cut at 2,500 tokens.

   The last reply is told to answer without tools.
4. **Best so far on stop.** Every reply carries the full findings, so the latest
   valid one is the result. An unusable reply ends the loop and keeps the
   previous findings.
5. **Read-only tools over an allow-list** (`review/agent/tools.py`):
   - only relative paths inside the repo;
   - `.git` and secrets files denied (`.env*`, keys, `*secret*`, `*credential*`);
   - capped results;
   - no subprocess or network. `grep` is Python `re` over the indexed files.
6. **Every step is logged**: its input tokens and each call's tool, arguments,
   result size, time and status. The eval saves this as `trace`.

## Alternatives

- **Native tool calling per provider.** It gives better-trained tool use, but
  means three adapters, and `claude -p` would need an MCP server.
- **An MCP server for `claude -p`.** It is native for Claude, but ties the loop's
  budgets and logging to the CLI's internal agent, which we don't control, and
  doesn't help Gemini or OpenAI.
- **A framework** (LangGraph, smolagents). The budgets and the trace are the
  parts worth owning, and the loop is short.

## Consequences

- Each step resends the whole transcript (the CLI is stateless per call), so
  cost grows with the number of steps. The token budget bounds it.
- A model trained for native tool calls may use JSON tool requests less well.
- On the seeded benchmark Haiku, left to decide, almost never calls a tool: the
  diff shows each bug. The eval therefore also runs a variant whose first reply
  must call one (`require_tools`).
