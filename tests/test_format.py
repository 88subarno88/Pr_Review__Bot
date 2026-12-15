import format as fmt
from config import SYSTEM_PROMPT


class FakeTokenizer:
    """Renders chat messages in a readable stand-in for a chat template."""

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert tokenize is False
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs)
        return text + ("<assistant>" if add_generation_prompt else "")


def test_training_text_is_the_rendered_chat():
    text = fmt.to_text({"diff_hunk": "+x = 1", "body": "Why?"}, FakeTokenizer())["text"]
    assert text.startswith("<system>") and text.endswith("<assistant>Why?</assistant>")


def test_build_messages_for_training_and_inference():
    train = fmt.build_messages("+x = 1", "Name this better.")
    assert [m["role"] for m in train] == ["system", "user", "assistant"]
    assert train[0]["content"] == SYSTEM_PROMPT
    assert train[1]["content"] == "Review this change:\n```diff\n+x = 1\n```"
    assert train[2]["content"] == "Name this better."
    assert [m["role"] for m in fmt.build_messages("+x = 1")] == ["system", "user"]


def test_fewshot_examples_come_from_train_and_are_short(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the default path must not depend on the working directory
    shots = fmt.load_fewshot(n=3)
    assert len(shots) == 3
    assert all(len(s["body"]) < 200 and len(s["diff_hunk"]) < 600 for s in shots)
    assert shots == fmt.load_fewshot(n=3)


def test_fewshot_prompt_puts_examples_before_the_question():
    shots = [{"diff_hunk": "+a", "body": "A?"}, {"diff_hunk": "+b", "body": "B?"}]
    prompt = fmt.build_fewshot_prompt("+c", shots)
    assert prompt.index("+a") < prompt.index("A?") < prompt.index("+b") < prompt.index("+c")
    assert prompt.count("<|im_start|>system") == 1
    assert prompt.endswith("<|im_start|>assistant\n")
