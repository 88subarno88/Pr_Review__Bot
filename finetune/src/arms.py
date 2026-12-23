"""S18's ablation arms: one factor changed at a time from the reference arm.

The reference is v1.1's recipe (config.py) trained for 1 epoch, since v1.1's
validation loss was lowest after epoch 1; v1.1 itself (2 epochs) is the epochs
arm. Every arm uses the same validation split, unfiltered, so validation loss is
comparable across arms (all three base models share Qwen2.5's tokenizer).
"""

import random
from dataclasses import asdict, dataclass, replace

import config

MODELS = {
    "1.5b": "unsloth/Qwen2.5-Coder-1.5B-Instruct",
    "3b": config.MODEL_ID,
    "7b": "unsloth/Qwen2.5-Coder-7B-Instruct",
}
MODULES = {
    "all": config.TARGET_MODULES,
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
}
# Comment types that ask for a change to the code (S6's labels); the rest are
# questions, style and nits.
ACTIONABLE = {"bug", "security", "performance", "design"}
FILTERS = ("all", "actionable", "changed", "teacher-bug")
# Data sets under finetune/data: v2's human comments, or S19's teacher comments
# (data/distill.py), the same hunks with the 7B teacher's comment as the target.
DATA = ("v2", "distill")


@dataclass(frozen=True)
class Arm:
    name: str
    model: str = "3b"
    rank: int = config.LORA_R
    modules: str = "all"
    filter: str = "all"
    fraction: float = 1.0
    epochs: float = 1.0
    data: str = "v2"

    @property
    def alpha(self) -> int:
        return 2 * self.rank

    def describe(self) -> dict:
        return {
            **asdict(self),
            "model_id": MODELS[self.model],
            "alpha": self.alpha,
            "target_modules": MODULES[self.modules],
        }


REF = Arm("ref")
ARMS = {
    arm.name: arm
    for arm in [
        REF,
        replace(REF, name="data-actionable", filter="actionable"),
        replace(REF, name="data-changed", filter="changed"),
        replace(REF, name="r8", rank=8),
        replace(REF, name="r32", rank=32),
        replace(REF, name="attention", modules="attention"),
        replace(REF, name="size-25", fraction=0.25),
        replace(REF, name="size-50", fraction=0.5),
        replace(REF, name="base-1.5b", model="1.5b"),
        replace(REF, name="base-7b", model="7b"),
        # S19: the student, distilled from the 7B teacher's comments.
        replace(REF, name="distill", data="distill"),
        replace(REF, name="distill-bugs", data="distill", filter="teacher-bug"),
    ]
}


def keep(row: dict, filter: str) -> bool:
    if filter == "all":
        return True
    if filter == "actionable":
        return row.get("comment_type") in ACTIONABLE
    if filter == "changed":
        return bool(row.get("changed_after_comment"))
    if filter == "teacher-bug":  # the teacher's comment names one of the ten bug types
        return row.get("teacher_category") is not None
    raise ValueError(f"unknown filter {filter!r}; use one of {FILTERS}")


def subsample(n: int, fraction: float, seed: int = config.SEED) -> list[int]:
    """Indices of a fixed random `fraction` of n rows, in file order.

    The same seed gives nested subsets: the 25% rows are all in the 50% rows.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return sorted(order[: round(n * fraction)])


def select(rows: list[dict], arm: Arm) -> list[int]:
    """Indices of the training rows an arm trains on."""
    kept = [i for i, row in enumerate(rows) if keep(row, arm.filter)]
    return [kept[i] for i in subsample(len(kept), arm.fraction)]
