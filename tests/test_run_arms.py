"""S18's one-go runner: what it trains, skips and checks after uploading."""

import arms
import pytest
import run_arms


class FakeApi:
    def __init__(self, files=()):
        self.files = set(files)
        self.uploaded = []

    def list_repo_files(self, repo):
        return sorted(self.files)

    def upload_folder(self, folder_path, path_in_repo, repo_id, ignore_patterns, commit_message):
        self.uploaded.append(path_in_repo)
        self.files.update(f"{path_in_repo}/{n}" for n in run_arms.NEEDED)


def complete(arm):
    return [run_arms.hub_path(arm, n) for n in run_arms.NEEDED]


def test_order_covers_every_arm_once():
    assert sorted(run_arms.ORDER) == sorted(arms.ARMS)
    assert run_arms.ORDER[-2:] == ["ref", "r8"]  # already trained once on Colab


def test_only_complete_adapters_count_as_done():
    api = FakeApi([*complete("r32"), run_arms.hub_path("ref", "adapter_config.json")])
    assert run_arms.done_on_hub(api, "repo") == {"r32"}
    assert run_arms.todo(["r32", "ref", "r8"], {"r32"}) == ["ref", "r8"]


def test_upload_is_checked(tmp_path):
    api = FakeApi()
    run_arms.upload(api, "repo", "size-25", tmp_path)
    assert api.uploaded == ["adapters/size-25"]

    class Lossy(FakeApi):
        def upload_folder(self, **kw):
            pass

    with pytest.raises(RuntimeError, match="missing"):
        run_arms.upload(Lossy(), "repo", "size-25", tmp_path)


def test_resume_only_with_a_checkpoint(tmp_path):
    assert not run_arms.has_checkpoint(tmp_path)
    (tmp_path / "checkpoints" / "checkpoint-250").mkdir(parents=True)
    assert run_arms.has_checkpoint(tmp_path)
