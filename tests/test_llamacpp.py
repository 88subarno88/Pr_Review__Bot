"""S18's llama-server backend: the right weights or no run."""

import json

import httpx
import pytest

from eval import systems
from eval.systems import LLAMACPP_OPTIONS, LlamaCppBackend

BLOB = "/models/blobs/sha256-base3b"
LORAS = [
    {"id": 0, "path": "/g/s18/ref.lora.gguf", "scale": 1.0},
    {"id": 1, "path": "/g/s18/r8.lora.gguf", "scale": 1.0},
]


def server(model_path=BLOB, loras=LORAS, sent=None):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"model_path": model_path})
        if request.url.path == "/lora-adapters":
            return httpx.Response(200, json=loras)
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"content": "Use a parameter.", "tokens_evaluated": 9, "tokens_predicted": 4}
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def backend(adapter, sent, **kw):
    client = server(sent=sent, **kw)
    return LlamaCppBackend(
        "http://x", "qwen2.5-coder:3b", adapter, base_path=BLOB, client=client, sleep=lambda s: 0
    )


def test_a_request_turns_on_only_its_own_adapter():
    sent = []
    reply = backend("r8", sent).generate("@@ -1 +1 @@\n-a\n+b")
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("Use a parameter.", 9, 4)
    assert sent[0]["lora"] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]
    assert {k: sent[0][k] for k in LLAMACPP_OPTIONS} == LLAMACPP_OPTIONS
    assert sent[0]["prompt"].endswith("<|im_start|>assistant\n")


def test_no_adapter_turns_every_adapter_off():
    sent = []
    backend(None, sent).generate("@@ -1 +1 @@\n-a\n+b")
    assert [a["scale"] for a in sent[0]["lora"]] == [0.0, 0.0]


def test_a_server_with_another_base_model_is_refused():
    with pytest.raises(SystemExit, match="not qwen2.5-coder:3b"):
        backend("ref", [], model_path="/models/blobs/sha256-other").generate("x")


def test_a_missing_adapter_is_refused():
    with pytest.raises(SystemExit, match="no size-25.lora.gguf"):
        backend("size-25", []).generate("x")


def test_options_match_the_ollama_ones():
    assert LLAMACPP_OPTIONS["temperature"] == systems.LOCAL_OPTIONS["temperature"]
    assert LLAMACPP_OPTIONS["n_predict"] == systems.LOCAL_OPTIONS["num_predict"]
    assert LLAMACPP_OPTIONS["repeat_penalty"] == systems.LOCAL_OPTIONS["repeat_penalty"]


def test_every_arm_is_a_free_text_local_system_on_its_base():
    assert systems.SYSTEMS["s18-base-7b"]["base"] == "qwen2.5-coder:7b"
    assert systems.SYSTEMS["s18-r8"]["base"] == "qwen2.5-coder:3b"
    assert systems.SYSTEMS["s18-none-1.5b"]["adapter"] is None
    for name, spec in systems.SYSTEMS.items():
        if name.startswith("s18-"):
            assert spec["backend"] == "local" and spec["free_text"]


def test_training_record_reads_the_last_validation_loss(tmp_path):
    from eval.ablations import training

    (tmp_path / "r8").mkdir()
    log = [
        {"loss": 2.9, "step": 10},
        {"eval_loss": 2.6, "step": 10},
        {"eval_loss": 2.5, "step": 20},
        {"train_runtime": 600.0, "train_loss": 2.7, "step": 20},
    ]
    (tmp_path / "r8" / "log_history.json").write_text(json.dumps(log))
    t = training("r8", tmp_path)
    assert (t["steps"], t["minutes"], t["val_loss"], t["train_loss"]) == (20, 10.0, 2.5, 2.7)


def test_the_chart_has_one_point_per_share():
    from eval.ablations import svg

    points = [{"share": s, "recall": (0.3, 0.2, 0.4), "f1": (0.4, 0.3, 0.5)} for s in (0, 0.25, 1)]
    out = svg(points)
    assert out.count("<circle") == 6 and "untuned" in out and "25%" in out
