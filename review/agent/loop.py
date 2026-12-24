"""The review agent's loop (S13, ADR 0006): our own, around any JSON backend.

Each step is one model call held to AGENT_SCHEMA: the findings so far, and
either tool calls or `done`. The tools run, their results are added to the
transcript, and the next step sees it all. The loop stops when the model is done,
asks for nothing, runs out of steps (MAX_STEPS) or of input tokens
(MAX_INPUT_TOKENS); the last step is told to answer without tools. The findings
of the latest valid reply are the result, so a stop always has the best so far.

Tool calling is in the reply's JSON rather than a provider's native tool API:
one loop then works for Gemini, OpenAI-compatible servers and Claude Code,
whose `claude -p` exposes no custom tools without an MCP server.
"""

import json
import logging
import time

from review.agent.tools import TOOLS, Workspace
from review.findings import FINDING_SCHEMA, parse_review
from review.pr import ReviewRequest, ReviewResult, approx_tokens, build_pr_prompt

log = logging.getLogger(__name__)

MAX_STEPS = 8
MAX_CALLS_PER_STEP = 3
MAX_INPUT_TOKENS = 80_000  # summed over the steps
MAX_RESULT_TOKENS = 2_500  # one tool result in the transcript

TOOL_CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": list(TOOLS)},
        "path": {"type": "string", "description": "read_file: the file; grep: a glob, or ''."},
        "start": {"type": "integer", "description": "read_file: first line (1 if unused)."},
        "end": {"type": "integer", "description": "read_file: last line (0 for a page)."},
        "pattern": {"type": "string", "description": "grep: a Python regex ('' if unused)."},
        "symbol": {"type": "string", "description": "find_references, get_definition: a name."},
    },
    "required": ["tool", "path", "start", "end", "pattern", "symbol"],
    "additionalProperties": False,
}
AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "What the PR does, so far."},
        "findings": {"type": "array", "items": FINDING_SCHEMA},
        "tool_calls": {"type": "array", "items": TOOL_CALL_SCHEMA},
        "done": {"type": "boolean", "description": "true when the findings are final."},
    },
    "required": ["summary", "findings", "tool_calls", "done"],
    "additionalProperties": False,
}

AGENT_INSTRUCTIONS = f"""

You can look at the rest of the repository before you answer, with read-only tools:
- read_file(path, start, end): lines of a file.
- grep(pattern, path): a regular expression over the repository's Python files;
  path is an optional glob such as "src/*.py".
- find_references(symbol): code that calls a function or method.
- get_definition(symbol): where a name is defined, with its code.

Each reply gives your findings so far and, if you need more context, up to
{MAX_CALLS_PER_STEP} tool calls; fill unused tool arguments with "" or 0. Use
tools only when the diff leaves a question open (what a called function returns,
whether it is async, how a value is used elsewhere). When the findings are
final, set done to true and leave tool_calls empty. You have at most {MAX_STEPS}
replies. Findings must point at changed lines of the diff."""

REQUIRE_TOOLS = (
    "Before you answer, check your findings against the code they depend on: this "
    "reply must make at least one tool call, with done false."
)
MUST_CALL = "## Step {step}\nNo tool was called. Call at least one tool before the final answer."
LAST_STEP = "This is your last reply: no more tools. Give your final findings, with done true."


def _args(call: dict) -> dict:
    keys = {"read_file": ("path", "start", "end"), "grep": ("pattern", "path"),
            "find_references": ("symbol",), "get_definition": ("symbol",)}  # fmt: skip
    return {k: call.get(k) for k in keys.get(call.get("tool"), ())}


def _clip(text: str, budget: int = MAX_RESULT_TOKENS) -> str:
    if approx_tokens(text) <= budget:
        return text
    return text[: budget * 4] + "\n(result cut to fit the budget)"


class AgentBackend:
    """A JSON backend (`inner`) that can call tools over `workspace` between replies.

    `workspace` may be given per request instead (the eval builds one per case):
    `request.workspace` wins. With `require_tools`, the first reply must call a
    tool (the eval's forced variant): an answer without one is sent back once.
    """

    needs_base_files = False

    def __init__(
        self,
        inner,
        workspace: Workspace | None = None,
        require_tools: bool = False,
        clock=time.perf_counter,
    ):
        self.inner, self.workspace, self.clock = inner, workspace, clock
        self.require_tools = require_tools
        self.name = f"{inner.name}+agent"
        self.model = getattr(inner, "model", None)
        self.system_prompt = inner.system_prompt + AGENT_INSTRUCTIONS

    @property
    def label(self) -> str:
        return f"{self.inner.label}, agent with tools"

    def review(self, request: ReviewRequest) -> ReviewResult:
        workspace = getattr(request, "workspace", None) or self.workspace
        base, skipped = build_pr_prompt(request, **getattr(self.inner, "prompt_options", {}))
        result = ReviewResult(skipped=skipped)
        if base is None:
            return result
        if workspace is None:
            raise ValueError("the agent needs a workspace (a repository checkout)")

        transcript: list[str] = []
        called = nudged = False
        for step in range(1, MAX_STEPS + 1):
            # Last if this is the final step, or if this prompt would take the run
            # past its input-token budget.
            upcoming = approx_tokens("\n".join([base, *transcript]))
            last = step == MAX_STEPS or result.usage.input_tokens + upcoming > MAX_INPUT_TOKENS
            must = self.require_tools and not called and not last
            note = LAST_STEP if last else (REQUIRE_TOOLS if must else "")
            prompt = "\n".join([base, *transcript, note]).rstrip()
            reply = self.inner.complete(self.system_prompt, prompt, AGENT_SCHEMA)
            result.usage.add(reply.input_tokens, reply.output_tokens, reply.cost_usd)
            result.raw.append(reply.text)
            entry = {"step": step, "input_tokens": reply.input_tokens, "calls": []}
            result.trace.append(entry)
            try:
                summary, findings, dropped = parse_review(reply.text)
                data = json.loads(reply.text)
            except ValueError as exc:
                result.errors.append(
                    f"step {step}: reply unusable ({exc}); kept the findings so far"
                )
                entry["error"] = str(exc)[:200]
                break
            result.summary, result.findings, result.errors = summary, findings, dropped
            calls = data.get("tool_calls") or []
            entry |= {"findings": len(findings), "done": bool(data.get("done"))}
            if must and not calls and not nudged:
                nudged = True  # sent back once; a second answer without tools stands
                transcript.append(MUST_CALL.format(step=step))
                continue
            if last or (data.get("done") and not must) or not calls:
                break
            called = True
            results = [f"## Step {step} tool results"]
            for call in calls[:MAX_CALLS_PER_STEP]:
                tool, args = call.get("tool", ""), _args(call)
                start = self.clock()
                output = _clip(workspace.call(tool, args))
                entry["calls"].append(
                    {"tool": tool, "args": args, "result_tokens": approx_tokens(output),
                     "seconds": round(self.clock() - start, 3),
                     "status": output.split(":", 1)[0] if output.startswith(("denied", "error"))
                     else "ok"}
                )  # fmt: skip
                results.append(f"### {tool}({json.dumps(args)})\n{output}")
            if len(calls) > MAX_CALLS_PER_STEP:
                results.append(f"(only the first {MAX_CALLS_PER_STEP} calls ran)")
            transcript.append("\n".join(results))
        return result
