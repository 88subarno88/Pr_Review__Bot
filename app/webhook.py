"""The webhook receiver: check GitHub's signature, queue a review, answer at once.

GitHub waits 10 seconds for an answer and redelivers on failure, so nothing slow
happens here: a `pull_request` event that asks for a review becomes one row in the
jobs table, keyed by its delivery id, and the worker does the rest. A redelivery
has the same id and queues nothing. Review-thread and review-comment events are
feedback on posted findings (app/feedback.py) and are recorded here directly.
"""

import hashlib
import hmac
import json
import logging

from fastapi import FastAPI, Request, Response
from starlette.concurrency import run_in_threadpool

from app import feedback
from app.store import NewJob

log = logging.getLogger("app.webhook")

REVIEW_ACTIONS = {"opened", "synchronize", "reopened", "ready_for_review"}


def signature_ok(secret: str, body: bytes, header: str | None) -> bool:
    """Whether `header` (X-Hub-Signature-256) is the HMAC-SHA256 of `body` under `secret`."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def job_for(event: str, delivery: str, payload: dict) -> NewJob | None:
    """The review a webhook asks for, or None if it asks for none."""
    if event != "pull_request" or payload.get("action") not in REVIEW_ACTIONS:
        return None
    pr = payload["pull_request"]
    if pr.get("draft") or pr.get("state") != "open":
        return None
    return NewJob(
        delivery_id=delivery,
        installation_id=int(payload["installation"]["id"]),
        repo=payload["repository"]["full_name"],
        pr_number=int(pr["number"]),
        head_sha=pr["head"]["sha"],
    )


def create_app(store, secret: str) -> FastAPI:
    app = FastAPI(
        title="PR reviewer",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        # the compose health check hits /healthz every few seconds; keep it out of traces
        telemetry={"exclude": lambda scope: scope.get("path") == "/healthz"},
    )

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.post("/webhook")
    async def webhook(request: Request):
        body = await request.body()
        if not signature_ok(secret, body, request.headers.get("X-Hub-Signature-256")):
            return Response(status_code=401)
        event = request.headers.get("X-GitHub-Event", "")
        delivery = request.headers.get("X-GitHub-Delivery", "")
        if event == "ping":
            return {"ok": True}
        if not delivery:
            return Response(status_code=400)
        try:
            payload = json.loads(body)
            if event in feedback.EVENTS:
                changed = await run_in_threadpool(feedback.from_webhook, event, payload, store)
                return {"feedback": changed}
            job = job_for(event, delivery, payload)
        except (ValueError, KeyError, TypeError):
            return Response(status_code=400)
        if job is None:
            return Response(status_code=202)
        queued = await run_in_threadpool(store.enqueue, job)
        log.info(
            "delivery %s for %s#%d: %s",
            delivery,
            job.repo,
            job.pr_number,
            "queued" if queued else "already queued",
        )
        return {"queued": queued}

    return app
