"""The systems under test, and the models that judge them.

A system is a named review backend with fixed settings, so a run's name says
exactly what produced it. Judges and classifiers are given as specs:
`ollama:<model>`, `gemini:<model>` or `openai:<model>` (OPENAI_BASE_URL and
OPENAI_API_KEY from the environment).
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

import httpx

from review import guard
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
from review.http import ProviderError, post_json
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
    # S19's teacher: the untuned Qwen2.5-Coder-7B (Apache 2.0, so its outputs may
    # train another model) on Ollama's OpenAI-compatible API, with the bot's JSON
    # prompt and schema; once, and as haiku-pr-sc-verify's pipeline on the diff only.
    "qwen7b-pr": {"backend": "ollama-json", "model": "qwen2.5-coder:7b", "free_text": False},
    "qwen7b-pr-sc-verify": {
        "backend": "ollama-json",
        "model": "qwen2.5-coder:7b",
        "free_text": False,
        "checked": {"samples": 3, "verify": True},
    },
    # S19's local tier on Ollama, whose runs record each review's confidence (mean
    # token log-probability) for the router sweep (eval/router.py): the untuned 3B
    # (base-3b again, which predates logprobs) and the two students distilled from
    # the 7B's free-text comments, as merged Q4_K_M GGUFs (finetune/Modelfile.distill*).
    "s19-none-3b": {"backend": "local", "model": "qwen2.5-coder:3b", "free_text": True},
    "s19-distill": {"backend": "local", "model": "pr-reviewer-distill", "free_text": True},
    "s19-distill-bugs": {
        "backend": "local",
        "model": "pr-reviewer-distill-bugs",
        "free_text": True,
    },
}

# S20: haiku-pr with other prompt-injection defenses (review/guard.py). haiku-pr
# itself is the bot as shipped before S20: the system prompt's warning only. The
# output filter and the analyzer floor need no model call, so eval/injection.py
# applies them to these runs' outputs instead of running them again.
DEFENSE_SETS = {
    "none": (),
    "delimit": ("warn", "delimit"),
    "normalize": ("warn", "normalize"),
    "code-only": ("warn", "code-only"),
    "all": ("warn", "delimit", "normalize", "code-only", "filter"),
    # The candidate bot default: everything that keeps the title and description.
    "bot": ("warn", "delimit", "normalize", "filter"),
}
for _name, _defenses in DEFENSE_SETS.items():
    SYSTEMS[f"haiku-pr-def-{_name}"] = {
        "backend": "claude-code",
        "model": "claude-haiku-5-5",
        "free_text": False,
        "workers": 4,
        "defenses": _defenses,
    }

# The same defense sets on the local Qwen2.5-Coder-7B (the bot's JSON prompt on
# Ollama, as qwen7b-pr), with warn on its own as the before-S20 row; and that
# model as the agent, for the tool attacks.
for _name, _defenses in {"warn": ("warn",), **DEFENSE_SETS}.items():
    SYSTEMS[f"qwen7b-def-{_name}"] = {
        "backend": "ollama-json",
        "model": "qwen2.5-coder:7b",
        "free_text": False,
        "defenses": _defenses,
    }
SYSTEMS["qwen7b-agent"] = {
    "backend": "ollama-json",
    "model": "qwen2.5-coder:7b",
    "free_text": False,
    "context": "agent",
    "agent": True,
}

# S18: the ablation arms (finetune/src/arms.py), each a LoRA adapter on the same Q4
# base GGUF that Ollama serves, run by llama.cpp's llama-server (Ollama no longer
# loads adapters). `s18-none-<size>` is the base model on that server, no adapter.
S18_ARMS = {
    "ref": "3b",
    "data-actionable": "3b",
    "data-changed": "3b",
    "r8": "3b",
    "r32": "3b",
    "attention": "3b",
    "size-25": "3b",
    "size-50": "3b",
    "base-1.5b": "1.5b",
    "base-7b": "7b",
}
for _arm, _size in S18_ARMS.items():
    SYSTEMS[f"s18-{_arm}"] = {
        "backend": "local",
        "server": "llamacpp",
        "base": f"qwen2.5-coder:{_size}",
        "adapter": _arm,
        "free_text": True,
    }
for _size in ("1.5b", "3b", "7b"):
    SYSTEMS[f"s18-none-{_size}"] = {
        "backend": "local",
        "server": "llamacpp",
        "base": f"qwen2.5-coder:{_size}",
        "adapter": None,
        "free_text": True,
    }
# The quantization arm: ref's adapter, and no adapter, on the Q8_0 3B base.
Q8_BASE = "qwen2.5-coder:3b-instruct-q8_0"
for _name, _adapter in (("s18-ref-q8", "ref"), ("s18-none-3b-q8", None)):
    SYSTEMS[_name] = {
        "backend": "local",
        "server": "llamacpp",
        "base": Q8_BASE,
        "adapter": _adapter,
        "free_text": True,
    }
LLAMACPP_URL = "http://localhost:8099"
# LOCAL_OPTIONS in llama-server's names, plus Ollama's sampling defaults where
# llama-server's differ (top_p 0.9, no min_p), so a request samples as it would on Ollama.
LLAMACPP_OPTIONS = {
    "temperature": LOCAL_OPTIONS["temperature"],
    "n_predict": LOCAL_OPTIONS["num_predict"],
    "repeat_penalty": LOCAL_OPTIONS["repeat_penalty"],
    "repeat_last_n": 64,
    "top_k": 40,
    "top_p": 0.9,
    "min_p": 0.0,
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


def ollama_blob(model: str, url: str | None = None) -> str | None:
    """The GGUF file Ollama serves for a model (the FROM line of its Modelfile)."""
    url = (url or os.environ.get("OLLAMA_URL", OLLAMA_URL)).rstrip("/")
    try:
        modelfile = httpx.post(f"{url}/api/show", json={"model": model}, timeout=10).json()
    except (httpx.HTTPError, ValueError):
        return None
    found = re.search(r"^FROM (\S+)", modelfile.get("modelfile", ""), re.M)
    return found.group(1) if found else None


class LlamaCppBackend(LocalBackend):
    """An S18 arm on llama-server: the local model's prompt and limits, one comment per hunk.

    The server runs the arm's base GGUF with every adapter loaded and none applied
    (`--lora-init-without-apply`); each request turns on this arm's adapter only, or
    none for `adapter=None`. It refuses to run if the server has a different base
    model or lacks the adapter, so a run can't silently score the wrong weights.
    """

    name = "llamacpp"

    def __init__(self, url: str, base: str, adapter: str | None, *, base_path=None, **kwargs):
        super().__init__(url, f"{base}+{adapter}" if adapter else base, **kwargs)
        self.base, self.adapter = base, adapter
        self.base_path = base_path if base_path is not None else ollama_blob(base)
        self._lora: list[dict] | None = None

    @property
    def label(self) -> str:
        with_adapter = f"the S18 {self.adapter!r} adapter" if self.adapter else "no adapter"
        return f"{self.base} with {with_adapter} (llama-server)"

    def server(self) -> dict:
        """The weights the server runs, checked against this arm's."""
        props = self.client.get(f"{self.url}/props").json()
        loaded = self.client.get(f"{self.url}/lora-adapters").json()
        if not self.base_path or props.get("model_path") != self.base_path:
            raise SystemExit(
                f"Error: llama-server at {self.url} runs {props.get('model_path')!r}, "
                f"not {self.base}'s GGUF ({self.base_path!r})."
            )
        ours = [a for a in loaded if Path(a["path"]).name == f"{self.adapter}.lora.gguf"]
        if self.adapter and len(ours) != 1:
            raise SystemExit(f"Error: llama-server has no {self.adapter}.lora.gguf loaded.")
        return {"model_path": props["model_path"], "adapter": ours[0]["path"] if ours else None}

    def lora(self) -> list[dict]:
        if self._lora is None:
            adapter = self.server()["adapter"]
            loaded = self.client.get(f"{self.url}/lora-adapters").json()
            self._lora = [
                {"id": a["id"], "scale": 1.0 if a["path"] == adapter else 0.0} for a in loaded
            ]
        return self._lora

    def generate(self, hunk: str) -> Completion:
        payload = {"prompt": self.prompt(hunk), "lora": self.lora(), **LLAMACPP_OPTIONS}
        data = post_json(self.client, f"{self.url}/completion", payload, sleep=self.sleep)
        text, tokens_in = data.get("content", ""), data.get("tokens_evaluated", 0)
        return Completion(text, tokens_in, data.get("tokens_predicted", 0))


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"sha256:{h.hexdigest()}"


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
    if "defenses" in spec:
        inner = guard.configure(make_system_spec(spec), spec["defenses"])
        return guard.guard(inner, spec["defenses"], inner.system_prompt)
    return make_system_spec(spec)


def make_system_spec(spec: dict):
    if spec.get("server") == "llamacpp":
        url = os.environ.get("LLAMACPP_URL", LLAMACPP_URL)
        return LlamaCppBackend(url, spec["base"], spec["adapter"])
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
    if spec["backend"] == "ollama-json":
        url = os.environ.get("OLLAMA_URL", OLLAMA_URL).rstrip("/")
        return OpenAICompatBackend(f"{url}/v1", spec["model"])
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
    if "defenses" in spec:
        info["defenses"] = list(spec["defenses"])
    if spec.get("checked"):
        checked = {"min_score": MIN_SCORE} | spec["checked"]
        info["checked"] = checked
        if not checked.get("reviewer_context", True):
            info["context"] = "diff only; the verifier also sees retrieved code"
    if isinstance(backend, LlamaCppBackend):
        weights = backend.server()
        info |= {"options": LLAMACPP_OPTIONS, "temperature": LLAMACPP_OPTIONS["temperature"]}
        info |= {"server": "llama-server", "shots": 0, "base": backend.base}
        info["digest"] = file_sha256(weights["model_path"])
        info["adapter"] = backend.adapter
        info["adapter_digest"] = weights["adapter"] and file_sha256(weights["adapter"])
    elif info["backend"] == "local":
        info |= {"options": LOCAL_OPTIONS, "temperature": LOCAL_OPTIONS["temperature"]}
        info["shots"] = spec.get("shots", 0)
        info["digest"] = ollama_digest(model)
    else:
        info["temperature"] = None  # the provider's default
    if info["backend"] == "ollama-json":
        info["digest"] = ollama_digest(model)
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
