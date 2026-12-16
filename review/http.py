"""The one place the review backends talk HTTP: a timeout, and retries with backoff."""

import logging
import time

import httpx

log = logging.getLogger(__name__)

# Rate limits and server-side failures are worth another try; anything else in
# the 4xx range (a bad key, a malformed request) will fail the same way again.
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_TIMEOUT = httpx.Timeout(120.0, connect=10.0)
MAX_RETRY_AFTER = 60.0


class ProviderError(RuntimeError):
    """A provider call failed for good: a non-retryable status, or retries ran out."""


def make_client(timeout: httpx.Timeout = DEFAULT_TIMEOUT) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def _retry_after(response: httpx.Response | None) -> float | None:
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return min(float(value), MAX_RETRY_AFTER) if value else None
    except ValueError:  # an HTTP date; rare enough to use our own backoff
        return None


def post_json(
    client: httpx.Client,
    url: str,
    payload: dict,
    *,
    headers: dict | None = None,
    retries: int = 4,
    backoff: float = 2.0,
    sleep=time.sleep,
) -> dict:
    """POST `payload` as JSON and return the JSON reply.

    Retries timeouts, connection errors and RETRY_STATUS replies up to `retries`
    times, waiting `backoff * 2**attempt` seconds (or the server's Retry-After).
    Error messages carry the status and the start of the body, never the headers,
    so an API key sent in a header can't end up in a log.
    """
    for attempt in range(retries + 1):
        response = None
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.TransportError as e:
            error = f"{type(e).__name__}: {e}"
        else:
            if response.status_code < 400:
                return response.json()
            error = f"HTTP {response.status_code}: {' '.join(response.text.split())[:300]}"
            if response.status_code not in RETRY_STATUS:
                raise ProviderError(error)

        if attempt == retries:
            raise ProviderError(f"gave up after {retries + 1} attempts; last error: {error}")
        delay = _retry_after(response) or backoff * 2**attempt
        log.warning("%s; retrying in %.0fs (%d/%d)", error, delay, attempt + 1, retries)
        sleep(delay)
    raise AssertionError("unreachable")
