"""The systems under test, and the models that judge them.

A system is a named review backend with fixed settings, so a run's name says
exactly what produced it. Judges and classifiers are given as specs:
`ollama:<model>`, `gemini:<model>` or `openai:<model>` (OPENAI_BASE_URL and
OPENAI_API_KEY from the environment).
"""

import json
import os
from functools import partial

import httpx

from review.backends import (
    GEMINI_MODEL,
    OLLAMA_URL,
    Completion,
    GeminiBackend,
    JsonBackend,
    LocalBackend,
    OpenAICompatBackend,
)
from review.prompting import (
    LOCAL_OPTIONS,
    LOCAL_SYSTEM_PROMPT,
    fewshot_prompt,
    pick_fewshot,
    user_turn,
)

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
    "gemini-pr": {"backend": "gemini", "model": GEMINI_MODEL, "free_text": False},
    # v1's "Gemini" row: the local model's prompt, one free-text comment per hunk.
    "gemini-hunk": {
        "backend": "gemini",
        "model": GEMINI_MODEL,
        "free_text": True,
        "per_hunk": True,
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
    if spec["backend"] == "local":
        url = os.environ.get("OLLAMA_URL", OLLAMA_URL)
        if spec.get("shots"):
            prompt = partial(fewshot_prompt, shots=load_shots(spec["shots"]))
            return LocalBackend(url, spec["model"], prompt=prompt)
        return LocalBackend(url, spec["model"])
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
        "context": "diff only",
    }
    if info["backend"] == "local":
        info |= {"options": LOCAL_OPTIONS, "temperature": LOCAL_OPTIONS["temperature"]}
        info["shots"] = spec.get("shots", 0)
        info["digest"] = ollama_digest(model)
    else:
        info["temperature"] = None  # the provider's default
    return info


def make_chat(spec: str) -> JsonBackend:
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
    raise SystemExit(f"Error: unknown judge provider {provider!r}; use ollama, gemini or openai.")


def slug(spec: str) -> str:
    """A model spec as a file name."""
    return spec.replace(":", "_").replace("/", "_")


def chat_info(spec: str) -> dict:
    provider, _, model = spec.partition(":")
    info = {"spec": spec, "provider": provider, "model": model}
    if provider == "ollama":
        info["digest"] = ollama_digest(model)
    return info
