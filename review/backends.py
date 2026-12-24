"""Review backends behind one interface (ADR 0002).

Every backend takes a ReviewRequest and returns a ReviewResult of validated
Findings. The adapters call each provider's HTTP API directly through
review.http, so each has the same timeout and retry policy and no SDK in between.
"""

import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from review.findings import REVIEW_SCHEMA, TRIAGE_SCHEMA, Finding, parse_review
from review.http import ProviderError, make_client, post_json
from review.obs import traced_call
from review.pr import (
    ReviewRequest,
    ReviewResult,
    Skipped,
    approx_tokens,
    build_pr_prompt,
    hunk_new_range,
    split_hunks,
)
from review.prompting import LOCAL_OPTIONS, local_prompt

log = logging.getLogger(__name__)

# The one place the Gemini model is named; finetune/src/config.py imports it.
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

LOCAL_MODEL = "pr-reviewer"
OLLAMA_URL = "http://localhost:11434"
# Training hunks were at most 1,500 characters (~400 tokens) and the model's
# context is 2,048 tokens, so longer hunks are skipped rather than truncated.
MAX_HUNK_TOKENS = 1_500
# Input tokens per PR for the local model: about two minutes on a 6 GB laptop GPU.
LOCAL_TOKEN_BUDGET = 30_000

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "system_prompt.txt"

REPAIR = (
    "Your previous reply could not be used ({error}). "
    "Reply again with only the JSON object the response schema describes."
)


@dataclass
class Completion:
    """One model reply and the tokens it cost."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    # Mean log-probability of the reply's tokens, if the server returned them (S19's
    # confidence signal: closer to 0 is surer).
    logprob: float | None = None


class ReviewBackend(Protocol):
    name: str
    needs_base_files: bool  # whether the bot should fetch pre-change files for context

    @property
    def label(self) -> str:
        """Backend and model, for the review footer."""
        ...

    def review(self, request: ReviewRequest) -> ReviewResult: ...


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        raise SystemExit(f"Error: system prompt not found at '{path}'.") from None


class JsonBackend:
    """A whole-PR review from a model that can be held to REVIEW_SCHEMA.

    Subclasses implement `complete(system, user, schema) -> Completion` for one
    provider. The eval's judge and classifier call `complete` with their own schemas.
    """

    name = "json"
    needs_base_files = True

    def __init_subclass__(cls, **kwargs):
        # Every provider's `complete` is one model call: trace it (review/obs.py).
        super().__init_subclass__(**kwargs)
        if "complete" in cls.__dict__ and not getattr(cls.complete, "traced", False):
            cls.complete = traced_call(cls.complete)

    def __init__(self, client: httpx.Client | None, system_prompt: str | None, sleep):
        self.client = client or make_client()
        self.system_prompt = system_prompt or load_system_prompt()
        self.sleep = sleep
        # build_pr_prompt's options for S20's prompt-side defenses (review.guard.configure).
        self.prompt_options: dict = {}

    def complete(self, system: str, user: str, schema: dict = REVIEW_SCHEMA) -> Completion:
        raise NotImplementedError

    def _call(self, prompt: str, result: ReviewResult, schema: dict = REVIEW_SCHEMA) -> str:
        reply = self.complete(self.system_prompt, prompt, schema)
        result.usage.add(reply.input_tokens, reply.output_tokens, reply.cost_usd)
        result.raw.append(reply.text)
        return reply.text

    def review(self, request: ReviewRequest) -> ReviewResult:
        prompt, skipped = build_pr_prompt(request, **self.prompt_options)
        result = ReviewResult(skipped=skipped)
        if prompt is None:
            return result
        schema = TRIAGE_SCHEMA if request.analyzer_reports else REVIEW_SCHEMA

        try:
            result.summary, result.findings, result.errors = parse_review(
                self._call(prompt, result, schema)
            )
        except ValueError as first:
            log.warning("%s reply unusable (%s); one repair retry", self.name, first)
            repair = f"{prompt}\n\n---\n\n{REPAIR.format(error=first)}"
            try:
                result.summary, result.findings, result.errors = parse_review(
                    self._call(repair, result, schema)
                )
            except ValueError as second:
                log.error("%s reply still unusable after the repair retry: %s", self.name, second)
                result.errors = [f"The {self.name} reply was not valid JSON, even after one retry."]
        return result


class GeminiBackend(JsonBackend):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = GEMINI_MODEL,
        *,
        client: httpx.Client | None = None,
        system_prompt: str | None = None,
        max_output_tokens: int = 16_384,  # Gemini 3 models count thinking tokens here too
        sleep=time.sleep,
    ):
        super().__init__(client, system_prompt, sleep)
        self.api_key, self.model, self.max_output_tokens = api_key, model, max_output_tokens

    @property
    def label(self) -> str:
        return f"Gemini ({self.model})"

    def complete(self, system: str, user: str, schema: dict | None = REVIEW_SCHEMA) -> Completion:
        """A reply held to `schema`, or free text if `schema` is None."""
        # No temperature: Gemini 3 models ignore sampling settings, and later ones reject them.
        config: dict = {"maxOutputTokens": self.max_output_tokens}
        if schema is not None:
            config |= {"responseMimeType": "application/json", "responseJsonSchema": schema}
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": config,
        }
        data = post_json(
            self.client,
            GEMINI_URL.format(model=self.model),
            payload,
            headers={"x-goog-api-key": self.api_key},
            sleep=self.sleep,
        )
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Gemini returned no answer: {data.get('promptFeedback')}")
        candidate = candidates[0]
        if candidate.get("finishReason") not in (None, "STOP"):
            log.warning("Gemini stopped early: %s", candidate.get("finishReason"))
        usage = data.get("usageMetadata") or {}
        log.info("Gemini usage: %s", usage)
        parts = (candidate.get("content") or {}).get("parts") or []
        return Completion(
            "".join(p.get("text", "") for p in parts if not p.get("thought")),
            usage.get("promptTokenCount", 0),
            # Thinking tokens are billed as output.
            usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
        )


class OpenAICompatBackend(JsonBackend):
    """Any server with the OpenAI chat completions API and JSON-schema output:
    OpenAI itself, a cross-family judge or teacher, vLLM, or Ollama's /v1."""

    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        client: httpx.Client | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,  # None: the server's default
        sleep=time.sleep,
    ):
        super().__init__(client, system_prompt, sleep)
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.temperature = temperature

    @property
    def label(self) -> str:
        return f"{self.model} (OpenAI-compatible API)"

    def complete(self, system: str, user: str, schema: dict = REVIEW_SCHEMA) -> Completion:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            },
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        data = post_json(
            self.client,
            f"{self.base_url}/chat/completions",
            payload,
            headers=headers,
            sleep=self.sleep,
        )
        message = ((data.get("choices") or [{}])[0]).get("message") or {}
        if message.get("refusal"):
            raise ProviderError(f"{self.model} refused: {message['refusal']}")
        usage = data.get("usage") or {}
        log.info("%s usage: %s", self.model, usage)
        return Completion(
            message.get("content") or "",
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
        )


# The local model writes one free-text comment per hunk. Its code fences are
# noise, except a ```suggestion block, which is the fix and is kept as is.
_SUGGESTION = re.compile(r"```suggestion[^\n]*\n(.*?)(?:```|\Z)", re.S)
_HUNK_HEADER = re.compile(r"@@ [^@]* @@")


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"```\w*", "", text)).strip()


def clean_comment(text: str) -> str:
    """Collapse the prose to one line each side of any suggestion block; keep the blocks."""
    parts, last = [], 0
    for match in _SUGGESTION.finditer(text):
        parts += [
            _flatten(text[last : match.start()]),
            f"```suggestion\n{match.group(1).rstrip()}\n```",
        ]
        last = match.end()
    parts.append(_flatten(text[last:]))
    return "\n".join(p for p in parts if p)


def mean_logprob(tokens: list[dict] | None) -> float | None:
    """The mean of Ollama's per-token log-probabilities, or None without them."""
    values = [t["logprob"] for t in tokens or [] if "logprob" in t]
    return sum(values) / len(values) if values else None


def hunk_finding(path: str, hunk: str, reply: str) -> Finding | None:
    """The local model's reply as a finding spanning the hunk, or None if it said nothing.

    Category is `other` and severity unknown until S7's classifier assigns them.
    """
    match = _SUGGESTION.search(reply)
    suggestion = match.group(1).rstrip() if match else ""
    claim = _flatten(_SUGGESTION.sub(" ", reply))
    if len(claim) < 5 and not suggestion:
        return None
    start, end = hunk_new_range(hunk)
    return Finding(
        file=path,
        line_start=start,
        line_end=end,
        severity=None,
        category="other",
        claim=claim or "Suggested change:",
        suggestion=suggestion,
    )


class LocalBackend:
    """The fine-tuned model on Ollama: one comment per hunk, sent the exact training prompt.

    `prompt` builds the raw prompt for a hunk; the eval passes a few-shot one.
    """

    name = "local"
    needs_base_files = False

    def __init__(
        self,
        url: str = OLLAMA_URL,
        model: str = LOCAL_MODEL,
        *,
        client: httpx.Client | None = None,
        max_hunk_tokens: int = MAX_HUNK_TOKENS,
        token_budget: int = LOCAL_TOKEN_BUDGET,
        prompt: Callable[[str], str] = local_prompt,
        sleep=time.sleep,
    ):
        self.url, self.model, self.prompt = url.rstrip("/"), model, prompt
        self.client = client or make_client()
        self.max_hunk_tokens, self.token_budget = max_hunk_tokens, token_budget
        self.sleep = sleep

    @property
    def label(self) -> str:
        return f"the fine-tuned local model ({self.model}, Ollama)"

    @traced_call
    def generate(self, hunk: str) -> Completion:
        payload = {
            "model": self.model,
            "prompt": self.prompt(hunk),
            "raw": True,
            "stream": False,
            "logprobs": True,  # sampling is unchanged; they are the router's signal
            "options": LOCAL_OPTIONS,
        }
        data = post_json(self.client, f"{self.url}/api/generate", payload, sleep=self.sleep)
        return Completion(
            data.get("response", ""),
            data.get("prompt_eval_count", 0),
            data.get("eval_count", 0),
            logprob=mean_logprob(data.get("logprobs")),
        )

    def review(self, request: ReviewRequest) -> ReviewResult:
        result, used = ReviewResult(), 0
        for f in request.files:
            if not f.patch:
                result.skipped.append(Skipped(f.path, "no text diff (binary, empty or too large)"))
                continue
            for hunk in split_hunks(f.patch):
                hunk = hunk.strip()
                cost = approx_tokens(hunk)
                header = _HUNK_HEADER.search(hunk)
                where = f"hunk `{header.group(0) if header else hunk[:40]}`"
                if cost > self.max_hunk_tokens:
                    reason = f"{where} too long for the local model (~{cost:,} tokens)"
                elif used + cost > self.token_budget:
                    reason = f"{where} over the PR token budget ({self.token_budget:,})"
                else:
                    used += cost
                    reply = self.generate(hunk)
                    result.usage.add(reply.input_tokens, reply.output_tokens, reply.cost_usd)
                    result.raw.append(reply.text)
                    if reply.logprob is not None:  # the PR is as sure as its least sure hunk
                        known = result.confidence if result.confidence is not None else 0.0
                        result.confidence = min(known, reply.logprob)
                    finding = hunk_finding(f.path, hunk, reply.text)
                    if finding:
                        result.findings.append(finding)
                    continue
                result.skipped.append(Skipped(f.path, reason))
        return result


def make_backend(env=os.environ) -> ReviewBackend:
    """The backend named by BACKEND: gemini (default), local or openai, with the
    prompt-side defenses of DEFENSES set (review.guard; the rest are `guard.guard`'s)."""
    from review import guard  # review.guard imports review.pr, as this module does

    return guard.configure(_make_backend(env), guard.parse(env.get("DEFENSES")))


def _make_backend(env) -> ReviewBackend:
    name = env.get("BACKEND", "gemini")
    if name == "gemini":
        if not env.get("GEMINI_API_KEY"):
            raise SystemExit("Error: GEMINI_API_KEY is not set.")
        return GeminiBackend(env["GEMINI_API_KEY"], env.get("GEMINI_MODEL", GEMINI_MODEL))
    if name == "local":
        return LocalBackend(env.get("OLLAMA_URL", OLLAMA_URL), env.get("LOCAL_MODEL", LOCAL_MODEL))
    if name == "openai":
        missing = [k for k in ("OPENAI_BASE_URL", "OPENAI_MODEL") if not env.get(k)]
        if missing:
            raise SystemExit(f"Error: BACKEND=openai needs {', '.join(missing)}.")
        return OpenAICompatBackend(
            env["OPENAI_BASE_URL"], env["OPENAI_MODEL"], env.get("OPENAI_API_KEY")
        )
    raise SystemExit(f"Error: unknown BACKEND {name!r}; use gemini, local or openai.")
