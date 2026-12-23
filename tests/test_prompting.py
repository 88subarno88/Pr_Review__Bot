"""The model must be served exactly the prompt it was trained on."""

import json
from pathlib import Path

import config
import format as fmt
import jinja2
import pytest
import train

from review import prompting
from review.backends import LocalBackend
from review.pr import ChangedFile, ReviewRequest

ROOT = Path(__file__).resolve().parents[1]
DIFF = "@@ -1,2 +1,2 @@\n-def f(x): return x\n+def f(x): return x / 0\n"


def qwen_template(messages, add_generation_prompt):
    """Render with the chat template stored in the v1 GGUF and tokenizer."""
    env = jinja2.Environment()
    env.filters["tojson"] = json.dumps
    source = (ROOT / "prompts" / "qwen2.5_chat_template.jinja").read_text()
    template = env.from_string(source)
    return template.render(messages=messages, add_generation_prompt=add_generation_prompt)


class TemplateTokenizer:
    """What tokenizer.apply_chat_template returns, without loading a tokenizer."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        return qwen_template(messages, add_generation_prompt)


@pytest.mark.parametrize("body", [None, "Division by zero."])
def test_render_chatml_matches_the_model_template(body):
    messages = prompting.build_messages(DIFF, body)
    generation = body is None
    assert prompting.render_chatml(messages, generation) == qwen_template(messages, generation)


def test_serving_prompt_is_the_training_text_up_to_the_answer():
    trained = fmt.to_text({"diff_hunk": DIFF, "body": "Division by zero."}, TemplateTokenizer())
    served = prompting.local_prompt(DIFF)
    assert trained["text"] == served + "Division by zero.<|im_end|>\n"


def test_one_system_prompt_everywhere():
    assert config.SYSTEM_PROMPT == prompting.LOCAL_SYSTEM_PROMPT
    assert prompting.build_messages(DIFF)[0]["content"] == prompting.LOCAL_SYSTEM_PROMPT
    assert prompting.LOCAL_SYSTEM_PROMPT in prompting.local_prompt(DIFF)


def test_modelfile_sets_no_prompt_of_its_own():
    modelfile = (ROOT / "finetune" / "Modelfile").read_text()
    directives = [line.split()[0] for line in modelfile.splitlines() if line and line[0] != "#"]
    assert "SYSTEM" not in directives and "TEMPLATE" not in directives


def test_bot_sends_the_raw_training_prompt(respx_mock):
    route = respx_mock.post("http://localhost:11434/api/generate").respond(
        json={"response": "Check for a zero divisor first."}
    )
    request = ReviewRequest("t", "", [ChangedFile("a.py", "modified", DIFF)])
    LocalBackend().review(request)

    sent = json.loads(route.calls[0].request.content)
    assert sent["raw"] is True
    assert sent["prompt"] == prompting.local_prompt(DIFF.strip())
    assert sent["options"] == prompting.LOCAL_OPTIONS


def test_training_masks_everything_before_the_answer():
    text = fmt.to_text({"diff_hunk": DIFF, "body": "Why /0?"}, TemplateTokenizer())["text"]
    # The markers the loss mask uses appear exactly once, so it can't misfire.
    assert text.count(prompting.INSTRUCTION_START) == 1
    assert text.count(prompting.RESPONSE_START) == 1
    train.check_response_only(text, "Why /0?<|im_end|>\n")
    with pytest.raises(RuntimeError, match="Loss mask is wrong"):
        train.check_response_only(text, text)


def test_trained_text_keeps_only_unmasked_tokens():
    class CharTokenizer:
        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    ids = [ord(c) for c in "promptanswer"]
    labels = [-100] * 6 + ids[6:]
    assert train.trained_text(ids, labels, CharTokenizer()) == "answer"


def test_train_can_resume_and_keeps_v1_hyperparameters():
    args = train.parse_args(["--out", "x", "--resume"])
    assert args.resume and train.settings(args)["epochs"] == 2
    assert not train.parse_args(["--out", "x"]).resume
