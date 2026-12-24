"""Contract tests: each adapter against recorded (or documented) provider replies."""

import json
from pathlib import Path

import httpx
import pytest

from review import backends
from review.backends import (
    GEMINI_MODEL,
    GeminiBackend,
    LocalBackend,
    OpenAICompatBackend,
    clean_comment,
    hunk_finding,
    make_backend,
    mean_logprob,
)
from review.findings import REVIEW_SCHEMA
from review.http import ProviderError, post_json
from review.pr import ChangedFile, ReviewRequest

FIXTURES = Path(__file__).parent / "fixtures"
GEMINI_URL = backends.GEMINI_URL.format(model=GEMINI_MODEL)
OLLAMA = "http://localhost:11434/api/generate"
OPENAI = "http://vllm.test/v1/chat/completions"

# The diff the fixtures were recorded on.
PATCH = (
    "@@ -10,3 +10,5 @@ def get_user(db, request):\n"
    "     conn = db.connect()\n"
    '-    rows = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,))\n'
    '+    user_id = request.args.get("id")\n'
    '+    query = "SELECT * FROM users WHERE id = " + user_id\n'
    "+    rows = conn.execute(query)\n"
    "     return rows.fetchone()\n"
)
REQUEST = ReviewRequest(
    "Look up users by id",
    "Reads the id from the query string.",
    [ChangedFile("app/db.py", "modified", PATCH, base_content="def get_user(db, request):\n")],
)


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def no_sleep(seconds):
    pass


def sent_json(route, i=0):
    return json.loads(route.calls[i].request.content)


def gemini_reply(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}


# Gemini


def test_gemini_returns_validated_findings(respx_mock):
    route = respx_mock.post(GEMINI_URL).respond(json=fixture("gemini_generate.json"))
    result = GeminiBackend("k", system_prompt="SYS", sleep=no_sleep).review(REQUEST)

    [finding] = result.findings
    assert (finding.file, finding.line_start, finding.line_end) == ("app/db.py", 12, 13)
    assert finding.category == "sql_injection" and finding.severity == "critical"
    assert "SQL injection" in result.summary and result.errors == []
    assert route.call_count == 1


def test_gemini_request_shape(respx_mock):
    route = respx_mock.post(GEMINI_URL).respond(json=fixture("gemini_generate.json"))
    GeminiBackend("secret-key", system_prompt="SYS", sleep=no_sleep).review(REQUEST)

    request = route.calls[0].request
    assert request.headers["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in str(request.url) and "key=" not in str(request.url)
    body = sent_json(route)
    # A real system instruction, not pasted into the user turn.
    assert body["systemInstruction"] == {"parts": [{"text": "SYS"}]}
    [turn] = body["contents"]
    assert turn["role"] == "user" and "SYS" not in turn["parts"][0]["text"]
    assert "   12 +    query =" in turn["parts"][0]["text"]  # numbered diff lines
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == REVIEW_SCHEMA
    assert "temperature" not in config


def test_gemini_ignores_thought_parts(respx_mock):
    reply = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "thinking...", "thought": True},
                        {"text": '{"summary": "Fine.", "findings": []}'},
                    ]
                }
            }
        ]
    }
    respx_mock.post(GEMINI_URL).respond(json=reply)
    result = GeminiBackend("k", system_prompt="S", sleep=no_sleep).review(REQUEST)
    assert result.summary == "Fine." and result.findings == []


def test_gemini_invalid_json_gets_one_repair_retry(respx_mock):
    good = fixture("gemini_generate.json")
    route = respx_mock.post(GEMINI_URL).mock(
        side_effect=[
            httpx.Response(200, json=gemini_reply('{"summary": "cut off')),
            httpx.Response(200, json=good),
        ]
    )
    result = GeminiBackend("k", system_prompt="S", sleep=no_sleep).review(REQUEST)
    assert len(result.findings) == 1 and result.errors == []
    retry = sent_json(route, 1)["contents"][0]["parts"][0]["text"]
    assert "Reply again with only the JSON object" in retry


def test_gemini_gives_up_after_the_repair_retry(respx_mock):
    route = respx_mock.post(GEMINI_URL).respond(json=gemini_reply("not json"))
    result = GeminiBackend("k", system_prompt="S", sleep=no_sleep).review(REQUEST)
    assert route.call_count == 2
    assert result.findings == [] and "not valid JSON" in result.errors[0]


def test_gemini_with_no_candidates_is_an_error(respx_mock):
    respx_mock.post(GEMINI_URL).respond(json={"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(ProviderError, match="SAFETY"):
        GeminiBackend("k", system_prompt="S", sleep=no_sleep).review(REQUEST)


def test_nothing_to_review_makes_no_call(respx_mock):
    route = respx_mock.post(GEMINI_URL)
    request = ReviewRequest("t", "", [ChangedFile("logo.png", "added", None)])
    result = GeminiBackend("k", system_prompt="S", sleep=no_sleep).review(request)
    assert route.call_count == 0
    assert [s.path for s in result.skipped] == ["logo.png"]


# OpenAI-compatible


def test_openai_compatible_returns_validated_findings(respx_mock):
    route = respx_mock.post(OPENAI).respond(json=fixture("openai_chat.json"))
    backend = OpenAICompatBackend("http://vllm.test/v1/", "qwen", "tok", system_prompt="SYS")
    [finding] = backend.review(REQUEST).findings
    assert (finding.line_start, finding.line_end, finding.confidence) == (12, 14, 1.0)

    request = route.calls[0].request
    assert request.headers["authorization"] == "Bearer tok"
    body = sent_json(route)
    assert body["model"] == "qwen"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["response_format"]["json_schema"]["schema"] == REVIEW_SCHEMA
    assert body["response_format"]["json_schema"]["strict"] is True


def test_openai_compatible_without_a_key_sends_no_auth_header(respx_mock):
    route = respx_mock.post(OPENAI).respond(json=fixture("openai_chat.json"))
    OpenAICompatBackend("http://vllm.test/v1", "qwen", system_prompt="S").review(REQUEST)
    assert "authorization" not in route.calls[0].request.headers


def test_openai_compatible_refusal_is_an_error(respx_mock):
    reply = {"choices": [{"message": {"content": None, "refusal": "I can't help with that."}}]}
    respx_mock.post(OPENAI).respond(json=reply)
    with pytest.raises(ProviderError, match="refused"):
        OpenAICompatBackend("http://vllm.test/v1", "m", system_prompt="S").review(REQUEST)


# Token usage, which the eval prices runs from


def test_gemini_counts_thinking_tokens_as_output(respx_mock):
    respx_mock.post(GEMINI_URL).respond(json=fixture("gemini_generate.json"))
    result = GeminiBackend("k", system_prompt="SYS", sleep=no_sleep).review(REQUEST)
    assert (result.usage.calls, result.usage.input_tokens) == (1, 1043)
    assert result.usage.output_tokens == 187 + 290
    assert len(result.raw) == 1


def test_a_repair_retry_counts_both_calls(respx_mock):
    respx_mock.post(GEMINI_URL).mock(
        side_effect=[
            httpx.Response(200, json=gemini_reply("not json")),
            httpx.Response(200, json=fixture("gemini_generate.json")),
        ]
    )
    result = GeminiBackend("k", system_prompt="SYS", sleep=no_sleep).review(REQUEST)
    assert result.usage.calls == 2 and result.raw[0] == "not json"
    assert len(result.findings) == 1


def test_openai_compatible_usage_and_custom_schema(respx_mock):
    route = respx_mock.post(OPENAI).respond(json=fixture("openai_chat.json"))
    backend = OpenAICompatBackend("http://vllm.test/v1", "m", system_prompt="S", temperature=0.0)
    schema = {"type": "object", "properties": {}}
    reply = backend.complete("S", "U", schema)
    assert (reply.input_tokens, reply.output_tokens) == (704, 169)
    body = sent_json(route)
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["temperature"] == 0.0


def test_openai_compatible_sends_no_temperature_by_default(respx_mock):
    route = respx_mock.post(OPENAI).respond(json=fixture("openai_chat.json"))
    OpenAICompatBackend("http://vllm.test/v1", "m", system_prompt="S").review(REQUEST)
    assert "temperature" not in sent_json(route)


def test_local_usage_and_custom_prompt(respx_mock):
    route = respx_mock.post(OLLAMA).respond(json=fixture("ollama_generate.json"))
    result = LocalBackend(prompt=lambda hunk: f"PROMPT {len(hunk)}").review(REQUEST)
    assert sent_json(route)["prompt"].startswith("PROMPT ")
    assert (result.usage.calls, result.usage.input_tokens, result.usage.output_tokens) == (
        1,
        144,
        72,
    )


# Local (Ollama)


def test_local_returns_one_finding_spanning_the_hunk(respx_mock):
    recorded = fixture("ollama_generate.json")
    respx_mock.post(OLLAMA).respond(json=recorded)
    [finding] = LocalBackend().review(REQUEST).findings
    assert (finding.file, finding.line_start, finding.line_end) == ("app/db.py", 10, 14)
    assert finding.category == "other" and finding.severity is None
    assert finding.claim == clean_comment(recorded["response"])


def test_local_reviews_each_hunk_and_drops_empty_replies(respx_mock):
    patch = "@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n@@ -10,2 +10,3 @@\n b = 1\n+c = 2\n"
    route = respx_mock.post(OLLAMA).mock(
        side_effect=[
            httpx.Response(200, json={"response": "Off by one in the loop."}),
            httpx.Response(200, json={"response": "ok"}),
        ]
    )
    request = ReviewRequest("t", "", [ChangedFile("a.py", "modified", patch)])
    findings = LocalBackend().review(request).findings
    assert route.call_count == 2
    assert [(f.line_start, f.claim) for f in findings] == [(1, "Off by one in the loop.")]


def test_local_confidence_is_the_least_sure_hunks_mean_logprob(respx_mock):
    patch = "@@ -1,2 +1,2 @@\n-a = 1\n+a = 2\n@@ -10,2 +10,3 @@\n b = 1\n+c = 2\n"
    lp = [{"logprob": -0.2}, {"logprob": -0.4}]
    route = respx_mock.post(OLLAMA).mock(
        side_effect=[
            httpx.Response(200, json={"response": "Off by one.", "logprobs": lp}),
            httpx.Response(200, json={"response": "Fine.", "logprobs": [{"logprob": -0.1}]}),
        ]
    )
    request = ReviewRequest("t", "", [ChangedFile("a.py", "modified", patch)])
    result = LocalBackend().review(request)
    assert sent_json(route)["logprobs"] is True
    assert result.confidence == pytest.approx(-0.3)


def test_local_confidence_is_none_without_logprobs(respx_mock):
    respx_mock.post(OLLAMA).respond(json=fixture("ollama_generate.json"))
    assert LocalBackend().review(REQUEST).confidence is None
    assert mean_logprob([]) is None and mean_logprob(None) is None


def test_local_reports_hunks_over_budget_instead_of_dropping_them(respx_mock):
    patch = "".join(f"@@ -{i},1 +{i},1 @@\n+x{i} = {i}\n" for i in range(1, 10))
    route = respx_mock.post(OLLAMA).respond(json={"response": "Looks risky here."})
    request = ReviewRequest("t", "", [ChangedFile("a.py", "modified", patch)])
    result = LocalBackend(token_budget=20).review(request)

    # Each hunk is ~6 tokens: three fit in 20, and the other six are listed.
    assert route.call_count == len(result.findings) == 3
    assert len(result.skipped) == 6
    assert result.skipped[0].reason == "hunk `@@ -4,1 +4,1 @@` over the PR token budget (20)"


def test_local_skips_a_hunk_too_long_for_the_model(respx_mock):
    patch = "@@ -1,1 +1,1 @@\n+" + "x" * 8000 + "\n"
    route = respx_mock.post(OLLAMA)
    request = ReviewRequest("t", "", [ChangedFile("big.py", "modified", patch)])
    result = LocalBackend().review(request)
    assert route.call_count == 0
    assert "too long for the local model" in result.skipped[0].reason


def test_clean_comment_keeps_suggestion_blocks():
    text = "Parameterize   it:\n```suggestion\n    db.execute(q, (uid,))\n```\n```python\nx\n```"
    assert (
        clean_comment(text) == "Parameterize it:\n```suggestion\n    db.execute(q, (uid,))\n```\nx"
    )


def test_hunk_finding_moves_the_suggestion_out_of_the_claim():
    reply = "Use a parameter.\n```suggestion\n    rows = conn.execute(q, (uid,))\n```"
    finding = hunk_finding("app/db.py", PATCH, reply)
    assert finding.claim == "Use a parameter."
    assert finding.suggestion == "    rows = conn.execute(q, (uid,))"


def test_hunk_finding_ignores_a_reply_with_nothing_in_it():
    assert hunk_finding("a.py", PATCH, "  ```  ") is None


# Retries


def test_retries_5xx_and_429_with_backoff(respx_mock):
    route = respx_mock.post(OLLAMA).mock(
        side_effect=[
            httpx.Response(503, text="high demand"),
            httpx.Response(429, headers={"retry-after": "7"}),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    waits = []
    with httpx.Client() as client:
        assert post_json(client, OLLAMA, {}, sleep=waits.append) == {"ok": True}
    assert route.call_count == 3
    assert waits == [2.0, 7.0]  # backoff, then the server's Retry-After


def test_retries_timeouts(respx_mock):
    respx_mock.post(OLLAMA).mock(
        side_effect=[httpx.ReadTimeout("timed out"), httpx.Response(200, json={})]
    )
    with httpx.Client() as client:
        assert post_json(client, OLLAMA, {}, sleep=no_sleep) == {}


def test_does_not_retry_a_client_error(respx_mock):
    route = respx_mock.post(OLLAMA).respond(400, text='{\n  "error": "API key not valid"\n}')
    # One line, so a log shows the provider's message and not just "{".
    with httpx.Client() as client, pytest.raises(ProviderError, match='HTTP 400: { "error"'):
        post_json(client, OLLAMA, {}, sleep=no_sleep)
    assert route.call_count == 1


def test_gives_up_after_the_last_retry(respx_mock):
    route = respx_mock.post(OLLAMA).respond(503)
    waits = []
    with httpx.Client() as client, pytest.raises(ProviderError, match="gave up after 3"):
        post_json(client, OLLAMA, {}, retries=2, sleep=waits.append)
    assert route.call_count == 3 and waits == [2.0, 4.0]


# Choosing a backend


def test_make_backend_picks_from_the_environment(monkeypatch):
    monkeypatch.setattr(backends, "load_system_prompt", lambda: "S")
    assert isinstance(make_backend({"GEMINI_API_KEY": "k"}), GeminiBackend)
    assert isinstance(make_backend({"BACKEND": "local"}), LocalBackend)
    env = {"BACKEND": "openai", "OPENAI_BASE_URL": "http://x/v1", "OPENAI_MODEL": "m"}
    assert isinstance(make_backend(env), OpenAICompatBackend)


@pytest.mark.parametrize(
    "env, message",
    [
        ({}, "GEMINI_API_KEY is not set"),
        ({"BACKEND": "openai"}, "needs OPENAI_BASE_URL, OPENAI_MODEL"),
        ({"BACKEND": "claude"}, "unknown BACKEND"),
    ],
)
def test_make_backend_explains_a_bad_setting(env, message):
    with pytest.raises(SystemExit, match=message):
        make_backend(env)
