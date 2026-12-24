"""S18's ablation arms and the training script's arm options."""

from pathlib import Path

import arms
import config
import pytest
import train
from format import load_jsonl

TRAIN = config.FINETUNE_DIR / "data" / "v2" / "train.jsonl"


@pytest.fixture(scope="module")
def rows():
    return load_jsonl(TRAIN)


def test_each_arm_changes_one_thing_from_the_reference():
    # distill-bugs is S19's filter on the distilled data, so it is compared to distill.
    for arm in arms.ARMS.values():
        base = arms.ARMS["distill" if arm.name == "distill-bugs" else "ref"].describe()
        changed = {
            k
            for k, v in arm.describe().items()
            if v != base[k] and k not in ("name", "alpha", "model_id", "target_modules")
        }
        assert len(changed) == (0 if arm is arms.REF else 1), arm.name


def test_teacher_bug_filter_keeps_rows_the_teacher_labelled():
    rows = [{"teacher_category": "sql_injection"}, {"teacher_category": None}, {}]
    assert arms.select(rows, arms.ARMS["distill-bugs"]) == [0]
    assert arms.ARMS["distill"].data == arms.ARMS["distill-bugs"].data == "distill"
    assert set(a.data for a in arms.ARMS.values()) <= set(arms.DATA)


def test_reference_is_v11_recipe_for_one_epoch():
    ref = arms.REF.describe()
    assert ref["model_id"] == config.MODEL_ID
    assert (ref["rank"], ref["alpha"]) == (config.LORA_R, config.LORA_ALPHA)
    assert ref["target_modules"] == config.TARGET_MODULES
    assert ref["epochs"] == 1


def test_filters_on_the_real_training_split(rows):
    counts = {name: len(arms.select(rows, arms.ARMS[name])) for name in arms.ARMS}
    assert counts["ref"] == len(rows) == 9950
    assert counts["data-actionable"] == 1112 + 75 + 421 + 1952
    assert counts["data-changed"] == 5752
    assert counts["size-50"] == 4975
    assert counts["size-25"] == 2488


def test_smaller_sizes_are_nested():
    half, quarter = set(arms.subsample(1000, 0.5)), set(arms.subsample(1000, 0.25))
    assert quarter < half
    assert arms.subsample(1000, 0.5) == sorted(half)  # file order kept


def test_bad_filter_and_fraction():
    with pytest.raises(ValueError):
        arms.keep({}, "nits")
    with pytest.raises(ValueError):
        arms.subsample(10, 0)


def test_train_accepts_an_arm():
    args = train.parse_args(["--out", "x", "--arm", "r8", "--gguf", "--quant", "q4_k_m", "q8_0"])
    assert args.arm == "r8" and args.quant == ["q4_k_m", "q8_0"]
    assert train.settings(args) == {
        "model_id": config.MODEL_ID,
        "rank": 8,
        "alpha": 16,
        "modules": config.TARGET_MODULES,
        "epochs": 1,
    }
    with pytest.raises(SystemExit):
        train.parse_args(["--out", "x", "--arm", "r64"])


def test_gguf_names():
    wanted = ["q4_k_m", "q8_0"]
    assert train.gguf_name("r8", Path("unsloth.Q4_K_M.gguf"), wanted) == "r8.Q4_K_M.gguf"
    assert train.gguf_name("ref", Path("model-q8_0.gguf"), wanted) == "ref.Q8_0.gguf"
    assert train.gguf_name("ref", Path("unsloth.F16.gguf"), wanted) is None


def test_find_ggufs_looks_beside_the_folder_and_skips_old_files(tmp_path):
    import os

    out = tmp_path / "gguf"
    (tmp_path / "gguf_gguf").mkdir()
    new = tmp_path / "gguf_gguf" / "unsloth.Q4_K_M.gguf"
    new.write_text("x")
    old = tmp_path / "old.Q4_K_M.gguf"
    old.write_text("x")
    os.utime(old, (0, 0))
    assert train.find_ggufs([out, tmp_path / "gguf_gguf", tmp_path], since=1) == [new]


def test_export_only_flag():
    assert train.parse_args(["--out", "x", "--arm", "ref", "--export-only"]).export_only
