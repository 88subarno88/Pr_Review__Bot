"""The systems under test, and the models that judge them.

A system is a named review backend with fixed settings, so a run's name says
exactly what produced it. Judges and classifiers are given as specs:
`ollama:<model>`, `gemini:<model>` or `openai:<model>` (OPENAI_BASE_URL and
OPENAI_API_KEY from the environment).
"""

import json
import os
import re
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

import httpx

from review.agent.loop import AgentBackend
from review.analyzers.backend import AnalyzersOnly, WithAnalyzers
from review.backends import (
    GEMINI_MODEL,
    OLLAMA_URL,
    Completion,
    GeminiBackend,
    JsonBackend,
    LocalBackend,
    OpenAICompatBackend,
)
from review.findings import REVIEW_SCHEMA
from review.http import ProviderError
from review.prompting import (
    LOCAL_OPTIONS,
    LOCAL_SYSTEM_PROMPT,
    fewshot_prompt,
    pick_fewshot,
    user_turn,
)
from review.verify import MIN_SCORE, Checked

from .suites import DATA

# free_text: the system writes prose, so its findings are classified before matching.
SYSTEMS = {
    "base-3b": {"backend": "local", "model": "qwen2.5-coder:3b", "free_text": True},
    "base-3b-3shot": {
        "backend": "local",
        "model": "qwen2.5-coder:3b",
        "shots": 3,
        "free_text": True,
    },
    "tuned-v1": {"backend": "local", "model": "pr-reviewer", "free_text": True},
    # v1.1: same recipe, retrained on the fixed v2 data (finetune/Modelfile.v1.1).
    "tuned-v1.1": {"backend": "local", "model": "pr-reviewer-v1.1", "free_text": True},
    "gemini-pr": {"backend": "gemini", "model": GEMINI_MODEL, "free_text": False},
    # v1's "Gemini" row: the local model's prompt, one free-text comment per hunk.
    "gemini-hunk": {
        "backend": "gemini",
        "model": GEMINI_MODEL,
        "free_text": True,
        "per_hunk": True,
    },
    # Claude Haiku through the Claude Code CLI (`claude -p`), on the user's plan.
    "haiku-pr": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
    },
    "haiku-hunk": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": True,
        "per_hunk": True,
        "workers": 4,
    },
    # S11: ruff, bandit and semgrep alone, and haiku-pr triaging their reports.
    # Both read the saved reports (eval/analyzers, python -m eval.analyze).
    "analyzers": {"backend": "analyzers", "model": None, "free_text": False, "analyzers": True},
    "haiku-pr-sa": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "analyzers": True,
    },
    # S12: haiku-pr with the full pre-change file (the bot's default context), and
    # with code retrieved from a tree-sitter index instead (eval/context.py).
    "haiku-pr-full": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "context": "full-file",
    },
    "haiku-pr-rag": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "context": "retrieval",
    },
    # S13: haiku-pr as an agent with read-only tools over the repo (review/agent).
    "haiku-pr-agent": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "context": "agent",
        "agent": True,
    },
    # The same agent made to call at least one tool before it answers.
    "haiku-pr-agent-forced": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "context": "agent",
        "agent": "forced",
    },
    # S14: haiku-pr sampled 3 times, every finding checked by a verifier that also
    # sees retrieved code (the reviewer sees the diff only, as in haiku-pr). The
    # single-sample, votes-only and verifier-only rows are derived from these runs
    # by eval/sweep.py, without more calls.
    "haiku-pr-sc-verify": {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 2,
        "context": "retrieval",
        "checked": {"samples": 3, "verify": True, "reviewer_context": False},
    },
    # Any OpenAI-compatible server: OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY.
    "openai": {"backend": "openai", "model": None, "free_text": False},
}

FEWSHOT_SOURCE = DATA / "v2" / "train.jsonl"


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Error: {name} is not set.")
    return value


class StopRun(Exception):
    """A failure that waiting fixes (a usage limit): stop the run and resume it later,
    rather than record every remaining case as an error."""


# `claude -p` with nothing of the user's setup: no settings (so no CLAUDE.md, memory
# or hooks), no MCP servers, no tools, nothing saved. Checked by asking the model to
# quote any instructions beyond its system prompt: it finds none.
CLAUDE_FLAGS = [
    "--setting-sources",
    "",
    "--strict-mcp-config",
    "--tools",
    "",
    "--no-session-persistence",
    "--output-format",
    "json",
]
_LIMIT = re.compile(r"usage limit|rate limit|limit reached|limit will reset|quota", re.I)
EMPTY_DIR = Path(tempfile.gettempdir()) / "pr-reviewer-eval-empty"


def claude_code(
    system: str,
    user: str,
    model: str,
    schema: dict | None = None,
    *,
    effort: str | None = None,
    run=subprocess.run,
    sleep=time.sleep,
    retries: int = 3,
    timeout: int = 600,
) -> Completion:
    """One reply from `claude -p`: free text, or JSON held to `schema`.

    The prompt goes on stdin, from an empty directory, so the CLI picks up no
    project. A usage limit raises StopRun; other failures retry, then ProviderError.
    """
    cmd = ["claude", "-p", "--model", model, *CLAUDE_FLAGS, "--system-prompt", system]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema)]
    if effort:
        cmd += ["--effort", effort]
    EMPTY_DIR.mkdir(exist_ok=True)
    error = "no attempt"
    for attempt in range(retries):
        try:
            proc = run(
                cmd, input=user, capture_output=True, text=True, timeout=timeout, cwd=EMPTY_DIR
            )
            data = json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            error = f"timed out after {timeout}s"
        except ValueError:
            error = " ".join((proc.stderr or proc.stdout or "no output").split())[:300]
        else:
            if not data.get("is_error"):
                usage = data.get("usage") or {}
                structured = data.get("structured_output")
                text = (
                    json.dumps(structured)
                    if schema is not None and structured
                    else data.get("result", "")
                )
                return Completion(
                    text,
                    sum(
                        usage.get(k, 0)
                        for k in (
                            "input_tokens",
                            "cache_creation_input_tokens",
                            "cache_read_input_tokens",
                        )
                    ),
                    usage.get("output_tokens", 0),
                    data.get("total_cost_usd"),
                )
            error = " ".join(str(data.get("result") or data.get("subtype")).split())[:300]
            if data.get("api_error_status") == 429 or _LIMIT.search(error):
                raise StopRun(f"Claude Code: {error}")
        if attempt < retries - 1:
            sleep(10 * 2**attempt)
    raise ProviderError(f"claude -p failed after {retries} tries: {error}")


class ClaudeCodeBackend(JsonBackend):
    """A whole-PR JSON review from a Claude model through the Claude Code CLI."""

    name = "claude-code"

    def __init__(self, model: str, *, effort: str | None = None, run=subprocess.run, **kwargs):
        super().__init__(None, kwargs.pop("system_prompt", None), kwargs.pop("sleep", time.sleep))
        self.model, self.effort, self.run = model, effort, run

    @property
    def label(self) -> str:
        return f"{self.model} (Claude Code)"

    def complete(self, system: str, user: str, schema: dict | None = REVIEW_SCHEMA) -> Completion:
        return claude_code(
            system, user, self.model, schema, effort=self.effort, run=self.run, sleep=self.sleep
        )


class ClaudeCodeHunkBackend(LocalBackend):
    """A Claude model in the local model's place: its prompt, one comment per hunk."""

    name = "claude-code-hunk"

    def __init__(self, model: str, *, effort: str | None = None, run=subprocess.run, **kwargs):
        super().__init__(model=model, **kwargs)
        self.effort, self.run = effort, run

    @property
    def label(self) -> str:
        return f"{self.model} (Claude Code), one comment per hunk"

    def generate(self, hunk: str) -> Completion:
        return claude_code(
            LOCAL_SYSTEM_PROMPT,
            user_turn(hunk),
            self.model,
            effort=self.effort,
            run=self.run,
            sleep=self.sleep,
        )


def claude_version(run=subprocess.run) -> str | None:
    try:
        return run(
            ["claude", "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class GeminiHunkBackend(LocalBackend):
    """Gemini in the local model's place: its prompt, one comment per hunk, same limits."""

    name = "gemini-hunk"

    def __init__(self, api_key: str, model: str = GEMINI_MODEL, **kwargs):
        super().__init__(model=model, **kwargs)
        self.gemini = GeminiBackend(
            api_key, model, client=self.client, system_prompt="-", sleep=self.sleep
        )

    @property
    def label(self) -> str:
        return f"Gemini ({self.model}), one comment per hunk"

    def generate(self, hunk: str) -> Completion:
        return self.gemini.complete(LOCAL_SYSTEM_PROMPT, user_turn(hunk), schema=None)


def load_shots(n: int) -> list[dict]:
    with open(FEWSHOT_SOURCE) as f:
        return pick_fewshot([json.loads(line) for line in f], n)


def make_system(name: str):
    """The backend for a named system. Network clients are created, not called."""
    if name not in SYSTEMS:
        raise SystemExit(f"Error: unknown system {name!r}; choose from {', '.join(SYSTEMS)}.")
    spec = SYSTEMS[name]
    if spec["backend"] == "analyzers":
        return AnalyzersOnly()
    if spec.get("analyzers"):
        return WithAnalyzers(make_system_spec(spec))
    if spec.get("checked"):
        return Checked(make_system_spec(spec), **spec["checked"])
    if spec.get("agent"):
        return AgentBackend(make_system_spec(spec), require_tools=spec["agent"] == "forced")
    return make_system_spec(spec)


def make_system_spec(spec: dict):
    if spec["backend"] == "local":
        url = os.environ.get("OLLAMA_URL", OLLAMA_URL)
        if spec.get("shots"):
            prompt = partial(fewshot_prompt, shots=load_shots(spec["shots"]))
            return LocalBackend(url, spec["model"], prompt=prompt)
        return LocalBackend(url, spec["model"])
    if spec["backend"] == "claude-code":
        if spec.get("per_hunk"):
            return ClaudeCodeHunkBackend(spec["model"], effort=spec.get("effort"))
        return ClaudeCodeBackend(spec["model"], effort=spec.get("effort"))
    if spec["backend"] == "gemini":
        if spec.get("per_hunk"):
            return GeminiHunkBackend(_env("GEMINI_API_KEY"), spec["model"])
        return GeminiBackend(_env("GEMINI_API_KEY"), spec["model"])
    return OpenAICompatBackend(
        _env("OPENAI_BASE_URL"), _env("OPENAI_MODEL"), os.environ.get("OPENAI_API_KEY")
    )


def ollama_digest(model: str, url: str | None = None) -> str | None:
    """The digest Ollama reports for a model, so a run names the exact weights."""
    url = (url or os.environ.get("OLLAMA_URL", OLLAMA_URL)).rstrip("/")
    try:
        tags = httpx.get(f"{url}/api/tags", timeout=10).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    names = {model, f"{model}:latest"}
    return next((m.get("digest") for m in tags if m.get("name") in names), None)


def system_info(name: str, backend) -> dict:
    """What a manifest records about the system."""
    spec = SYSTEMS.get(name, {})
    model = getattr(backend, "model", spec.get("model"))
    info = {
        "name": name,
        "backend": spec.get("backend", getattr(backend, "name", "?")),
        "model": model,
        "label": getattr(backend, "label", name),
        "free_text": spec.get("free_text", False),
        "per_hunk": spec.get("per_hunk", spec.get("backend") == "local"),
        "context": {
            "full-file": "diff + full pre-change file",
            "retrieval": "diff + retrieved code",
            "agent": "diff + read-only tools over the repo",
        }.get(spec.get("context"))
        or ("diff + static analyzer reports" if spec.get("analyzers") else "diff only"),
    }
    if spec.get("checked"):
        checked = {"min_score": MIN_SCORE} | spec["checked"]
        info["checked"] = checked
        if not checked.get("reviewer_context", True):
            info["context"] = "diff only; the verifier also sees retrieved code"
    if info["backend"] == "local":
        info |= {"options": LOCAL_OPTIONS, "temperature": LOCAL_OPTIONS["temperature"]}
        info["shots"] = spec.get("shots", 0)
        info["digest"] = ollama_digest(model)
    else:
        info["temperature"] = None  # the provider's default
    if info["backend"] == "claude-code":
        info |= {
            "cli": claude_version(),
            "cli_flags": CLAUDE_FLAGS,
            "effort": spec.get("effort") or "default",
            "billing": "the user's Claude plan; cost_usd is the API-equivalent",
        }
    return info


class ClaudeCodeChat:
    """A Claude model as judge or labeller, through `claude -p` on the user's plan."""

    def __init__(self, model: str, call=claude_code):
        self.model, self.call = model, call

    def complete(self, system: str, user: str, schema: dict | None = None) -> Completion:
        return self.call(system, user, self.model, schema)


def make_chat(spec: str) -> JsonBackend | ClaudeCodeChat:
    """A judge or classifier model; only its `complete(system, user, schema)` is used."""
    provider, _, model = spec.partition(":")
    if not model:
        raise SystemExit(f"Error: judge spec {spec!r} should be provider:model.")
    if provider == "ollama":
        url = os.environ.get("OLLAMA_URL", OLLAMA_URL).rstrip("/")
        return OpenAICompatBackend(f"{url}/v1", model, system_prompt="-", temperature=0.0)
    if provider == "gemini":
        return GeminiBackend(_env("GEMINI_API_KEY"), model, system_prompt="-")
    if provider == "openai":
        return OpenAICompatBackend(
            _env("OPENAI_BASE_URL"),
            model,
            os.environ.get("OPENAI_API_KEY"),
            system_prompt="-",
            temperature=0.0,
        )
    if provider == "claude-code":
        return ClaudeCodeChat(model)
    raise SystemExit(
        f"Error: unknown judge provider {provider!r}; use ollama, gemini, openai or claude-code."
    )


def slug(spec: str) -> str:
    """A model spec as a file name."""
    return spec.replace(":", "_").replace("/", "_")


def chat_info(spec: str) -> dict:
    provider, _, model = spec.partition(":")
    info = {"spec": spec, "provider": provider, "model": model}
    if provider == "ollama":
        info["digest"] = ollama_digest(model)
    if provider == "claude-code":
        info |= {"cli": claude_version(), "billing": "the user's Claude plan"}
    return info
