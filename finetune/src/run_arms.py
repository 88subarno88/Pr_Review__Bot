"""Train every S18 and S19 arm in one go, uploading each adapter to the Hub as it finishes.

Made for a Kaggle background run (finetune/S18_kaggle.ipynb), which may last up
to 12 hours. Run it again after a stop and it skips the arms already on the Hub
and resumes the one that was in progress from its last checkpoint:

    python finetune/src/run_arms.py --work /kaggle/working/s18

GGUFs are not built here; they are made from the adapters on a laptop.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import arms

REPO = "Ssubarno/pr-reviewer-ablations"
# Cheapest first, so a stop loses the least; ref and r8 last, as they were
# already trained once on Colab (their adapters are in Drive).
ORDER = [
    "distill-bugs",
    "distill",
    "size-25",
    "data-actionable",
    "size-50",
    "base-1.5b",
    "data-changed",
    "attention",
    "r32",
    "base-7b",
    "ref",
    "r8",
]
NEEDED = ("adapter_config.json", "adapter_model.safetensors", "log_history.json")
# S19's students are served by Ollama, which no longer loads adapters, so they also
# get a merged Q4_K_M GGUF (<arm>.Q4_K_M.gguf at the repo's root).
GGUF_ARMS = ("distill", "distill-bugs")
TRAIN = Path(__file__).with_name("train.py")

assert sorted(ORDER) == sorted(arms.ARMS)


def hub_path(arm: str, name: str = "") -> str:
    return f"adapters/{arm}/{name}".rstrip("/")


def todo(order: list[str], on_hub: set[str]) -> list[str]:
    """The arms still to train: those without a complete adapter on the Hub."""
    return [arm for arm in order if arm not in on_hub]


def has_checkpoint(out: Path) -> bool:
    return any((out / "checkpoints").glob("checkpoint-*"))


def done_on_hub(api, repo: str) -> set[str]:
    files = set(api.list_repo_files(repo))
    return {arm for arm in arms.ARMS if all(hub_path(arm, n) in files for n in NEEDED)}


def upload(api, repo: str, arm: str, out: Path) -> None:
    api.upload_folder(
        folder_path=str(out),
        path_in_repo=hub_path(arm),
        repo_id=repo,
        ignore_patterns=["checkpoints/*", "gguf/*"],
        commit_message=f"adapter: {arm}",
    )
    if arm not in done_on_hub(api, repo):
        raise RuntimeError(f"{arm}: upload finished but files are missing on {repo}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--work", type=Path, default=Path("/kaggle/working/s18"))
    p.add_argument("--repo", default=REPO)
    p.add_argument("--arms", nargs="+", choices=ORDER, default=ORDER)
    args = p.parse_args(argv)

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.repo, private=True, exist_ok=True)
    plan = todo(args.arms, done_on_hub(api, args.repo))
    print(f"to train ({len(plan)}): {' '.join(plan) or 'nothing'}", flush=True)

    failed = []
    for arm in plan:
        out = args.work / arm
        cmd = [sys.executable, str(TRAIN), "--arm", arm, "--out", str(out)]
        if has_checkpoint(out):
            cmd.append("--resume")
        start = time.time()
        print(f"\n=== {arm}: {' '.join(cmd[2:])}", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"=== {arm}: training FAILED; going on with the next arm", flush=True)
            failed.append(arm)
            continue
        upload(api, args.repo, arm, out)
        print(f"=== {arm}: done in {(time.time() - start) / 60:.0f} min, uploaded", flush=True)
        if arm in GGUF_ARMS:  # after the upload, so a failed export loses no adapter
            export = [*cmd[:2], "--arm", arm, "--out", str(out), "--export-only"]
            if subprocess.run([*export, "--push", args.repo]).returncode != 0:
                print(f"=== {arm}: GGUF export FAILED; the adapter is on the Hub", flush=True)
                failed.append(f"{arm} (GGUF)")

    left = todo(args.arms, done_on_hub(api, args.repo))
    print(f"\nnot on the Hub yet: {' '.join(left) or 'none'}", flush=True)
    if failed:
        print(f"failed: {' '.join(failed)}", flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
