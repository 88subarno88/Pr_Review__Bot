"""Tracing (S17): OpenTelemetry spans, exported over OTLP (Langfuse, or any backend).

One trace per PR review, named "review", with a `review_id`. Each model call is a
child span typed as a Langfuse generation: model, prompt version, tokens, cost;
its duration is the latency. Steps (collecting the diff, the cache, posting) are
spans too, with what they did as attributes.

Nothing here needs OpenTelemetry: without it (the GitHub Action installs only the
bot), or with no exporter set up, every span is a no-op. `setup()` turns export
on when OTEL_EXPORTER_OTLP_ENDPOINT is set (with OTEL_EXPORTER_OTLP_HEADERS for
the key); see .env.example.
"""

import functools
import json
import logging
import os
from contextlib import contextmanager

from review.pricing import cost_usd

log = logging.getLogger(__name__)

try:
    from opentelemetry import trace as _trace
except ImportError:  # the Action's install: no tracing
    _trace = None


class _NoSpan:
    def set_attribute(self, key, value):
        pass

    def set_attributes(self, attributes):
        pass


def _clean(attributes: dict | None) -> dict:
    """OpenTelemetry takes str, bool, int, float and lists of them; None is dropped
    and anything else becomes JSON."""
    out = {}
    for k, v in (attributes or {}).items():
        if v is None:
            continue
        out[k] = v if isinstance(v, str | bool | int | float) else json.dumps(v, default=str)
    return out


@contextmanager
def span(name: str, attributes: dict | None = None):
    if _trace is None:
        yield _NoSpan()
        return
    with _trace.get_tracer("pr-reviewer").start_as_current_span(
        name, attributes=_clean(attributes)
    ) as s:
        yield s


def set_attributes(s, attributes: dict) -> None:
    s.set_attributes(_clean(attributes))


def metadata(**values) -> dict:
    """Attributes Langfuse shows (and filters on) as the observation's metadata."""
    return {f"langfuse.observation.metadata.{k}": v for k, v in values.items()}


def traced_call(method):
    """Wrap a backend method that makes one model call and returns a Completion."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        model = getattr(self, "model", None)
        attributes = {
            "langfuse.observation.type": "generation",
            "gen_ai.system": getattr(self, "name", None),
            "gen_ai.request.model": model,
            **metadata(prompt_version=prompt_version(self)),
        }
        with span(f"{getattr(self, 'name', 'model')} call", attributes) as s:
            reply = method(self, *args, **kwargs)
            set_attributes(
                s,
                {
                    "gen_ai.usage.input_tokens": reply.input_tokens,
                    "gen_ai.usage.output_tokens": reply.output_tokens,
                    "gen_ai.usage.cost": cost_usd(
                        reply.input_tokens, reply.output_tokens, model, reply.cost_usd
                    ),
                },
            )
            return reply

    wrapper.traced = True
    return wrapper


def prompt_version(backend) -> str:
    """A short hash of the backend's system prompt (or prompt template)."""
    import hashlib

    prompt = getattr(backend, "system_prompt", None) or getattr(backend, "prompt", None) or ""
    if callable(prompt):
        prompt = getattr(prompt, "__name__", "")
    return hashlib.sha256(str(prompt).encode()).hexdigest()[:12]


def setup(service: str = "pr-reviewer", env=os.environ) -> bool:
    """Export spans over OTLP/HTTP if OTEL_EXPORTER_OTLP_ENDPOINT is set. True if on."""
    if _trace is None or not env.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    _trace.set_tracer_provider(provider)
    log.info("tracing to %s", env["OTEL_EXPORTER_OTLP_ENDPOINT"])
    return True
