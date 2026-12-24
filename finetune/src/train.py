"""QLoRA fine-tune of Qwen2.5-Coder-3B on PR review comments, with Unsloth.

Runs on a Colab T4 (or any CUDA GPU with ~8 GB). From a fresh Colab runtime:

    !git clone https://github.com/88subarno88/Pr_Review__Bot && %cd Pr_Review__Bot
    !pip install -q -r finetune/requirements.txt && pip install -q --no-deps -e .
    !python finetune/src/train.py --out finetune/adapters/v1.1 --gguf

A checkpoint is saved every 250 steps under `<out>/checkpoints`. If the runtime
disconnects, run the same command with `--resume` to continue from the last one.

S18's ablations train one arm each (finetune/src/arms.py, steps in
finetune/S18_COLAB.md):

    !python finetune/src/train.py --arm r8 --out /content/drive/MyDrive/s18/r8 \
        --wandb --gguf --push Ssubarno/pr-reviewer-ablations

The loss covers only the review comment (the assistant turn). Without that mask
the model also learns to reproduce the diff, which is what v1's outputs did.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import arms
import config
from format import to_text

from review.prompting import END, INSTRUCTION_START, RESPONSE_START

IGNORE_INDEX = -100


def trained_text(input_ids, labels, tokenizer) -> str:
    """The part of an example the loss is computed on, decoded."""
    kept = [tok for tok, label in zip(input_ids, labels, strict=True) if label != IGNORE_INDEX]
    return tokenizer.decode(kept)


def check_response_only(example_text: str, trained: str) -> None:
    """Fail fast unless exactly the comment (and its end marker) is trained on."""
    response = example_text.rsplit(RESPONSE_START, 1)[1]
    if trained.strip() != response.strip():
        raise RuntimeError(
            "Loss mask is wrong: expected only the assistant turn to be trained on.\n"
            f"Expected: {response[:200]!r}\nGot:      {trained[:200]!r}"
        )
    if not response.rstrip().endswith(END):
        raise RuntimeError(f"Assistant turn doesn't end with {END}: {response[-80:]!r}")


def gguf_name(arm: str, path: Path, wanted: list[str]) -> str | None:
    """`<arm>.<QUANT>.gguf` for a file Unsloth wrote, or None if it isn't one we asked for.

    Unsloth also leaves the full-size F16/BF16 file it quantized from; that one is skipped.
    """
    stem = path.name.upper()
    for quant in wanted:
        if quant.upper() in stem:
            return f"{arm}.{quant.upper()}.gguf"
    return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True, help="where to save the LoRA adapter")
    p.add_argument("--data", type=Path, help="default data/v2, or the arm's data set")
    p.add_argument("--arm", choices=sorted(arms.ARMS), help="an S18 ablation arm")
    p.add_argument("--epochs", type=float, help=f"default {config.EPOCHS}, or the arm's")
    p.add_argument("--max-steps", type=int, default=-1, help="for a quick smoke run")
    p.add_argument("--gguf", action="store_true", help="also export GGUFs for Ollama")
    p.add_argument("--quant", nargs="+", default=["q4_k_m"], help="GGUF quantizations")
    p.add_argument("--gguf-dir", type=Path, help="where to write GGUFs (default <out>/gguf)")
    p.add_argument("--push", metavar="REPO", help="upload GGUFs to this Hub repo (HF_TOKEN)")
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument(
        "--export-only",
        action="store_true",
        help="skip training: load the adapter saved in --out and export its GGUFs",
    )
    return p.parse_args(argv)


def settings(args) -> dict:
    """What to train: the arm's settings with --arm, otherwise config.py's (v1.1)."""
    arm = arms.ARMS[args.arm] if args.arm else None
    return {
        "model_id": arms.MODELS[arm.model] if arm else config.MODEL_ID,
        "rank": arm.rank if arm else config.LORA_R,
        "alpha": arm.alpha if arm else config.LORA_ALPHA,
        "modules": arms.MODULES[arm.modules] if arm else config.TARGET_MODULES,
        "epochs": args.epochs or (arm.epochs if arm else config.EPOCHS),
    }


def main(argv=None):
    args = parse_args(argv)
    arm = arms.ARMS[args.arm] if args.arm else None
    model_id, rank, alpha, modules, epochs = settings(args).values()
    name = args.arm or args.out.name
    if args.export_only:
        return export_saved(name, args)
    args.out.mkdir(parents=True, exist_ok=True)
    if arm:
        (args.out / "arm.json").write_text(json.dumps(arm.describe(), indent=2) + "\n")
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "pr-reviewer")
        # A fixed id, so a run resumed after a disconnect continues the same W&B run.
        os.environ.setdefault("WANDB_RUN_ID", f"s18-{name}" if arm else name)
        os.environ.setdefault("WANDB_RESUME", "allow")

    # Unsloth must be imported before transformers and TRL to patch them.
    from unsloth import FastLanguageModel  # noqa: I001
    from unsloth.chat_templates import train_on_responses_only
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_id, max_seq_length=config.MAX_SEQ_LEN, load_in_4bit=True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=modules,
        use_gradient_checkpointing="unsloth",
        random_state=config.SEED,
    )

    data_dir = args.data or config.FINETUNE_DIR / "data" / (arm.data if arm else "v2")
    files = {"train": str(data_dir / "train.jsonl"), "validation": str(data_dir / "val.jsonl")}
    data = load_dataset("json", data_files=files)
    if arm:
        data["train"] = data["train"].select(arms.select(data["train"].to_list(), arm))
        print(f"arm {arm.name}: {len(data['train'])} training rows")
    data = data.map(lambda row: to_text(row, tokenizer), remove_columns=["diff_hunk", "body"])

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        args=SFTConfig(
            output_dir=str(args.out / "checkpoints"),
            dataset_text_field="text",
            # One example per row, as v1. Unsloth packs rows by default since
            # 2026.12.13, which joins ~8 examples and breaks the loss mask check.
            packing=False,
            per_device_train_batch_size=config.BATCH_SIZE,
            gradient_accumulation_steps=config.GRAD_ACCUM,
            num_train_epochs=epochs,
            max_steps=args.max_steps,
            learning_rate=config.LEARNING_RATE,
            warmup_ratio=config.WARMUP_RATIO,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=config.EVAL_STEPS,
            save_strategy="steps",
            save_steps=config.SAVE_STEPS,
            save_total_limit=2,
            seed=config.SEED,
            report_to="wandb" if args.wandb else "none",
            run_name=name,
        ),
    )
    trainer = train_on_responses_only(
        trainer, instruction_part=INSTRUCTION_START, response_part=RESPONSE_START
    )
    first = trainer.train_dataset[0]
    check_response_only(
        tokenizer.decode(first["input_ids"]),
        trained_text(first["input_ids"], first["labels"], tokenizer),
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    (args.out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    if args.gguf:
        export_gguf(model, tokenizer, name, args)
    if arm:  # the adapter is saved; the checkpoints only fill up Drive
        shutil.rmtree(args.out / "checkpoints", ignore_errors=True)


def find_ggufs(roots: list[Path], since: float) -> list[Path]:
    """GGUF files written after `since` under any of `roots`.

    Unsloth's output folder has changed between versions (the given directory,
    or a sibling `<dir>_gguf`), so look in all the likely places.
    """
    found = set()
    for root in roots:
        if root.is_dir():
            found.update(p for p in root.rglob("*.gguf") if p.stat().st_mtime >= since)
    return sorted(found)


def export_gguf(model, tokenizer, name: str, args) -> None:
    import time

    out = args.gguf_dir or args.out / "gguf"
    start = time.time() - 1
    model.save_pretrained_gguf(str(out), tokenizer, quantization_method=args.quant)
    roots = [out, Path(f"{out}_gguf"), Path.cwd()]  # not /content: Drive is mounted there
    files = find_ggufs(roots, start)
    print("GGUFs written:", *files, sep="\n  ")
    if not args.push:
        return
    picked = [(path, gguf_name(name, path, args.quant)) for path in files]
    picked = [(path, target) for path, target in picked if target]
    missing = {f"{name}.{q.upper()}.gguf" for q in args.quant} - {t for _, t in picked}
    if missing:
        # Keep everything on disk so nothing is lost; the run can be exported again.
        raise RuntimeError(f"no file found for {sorted(missing)}; written: {files}")
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.push, private=True, exist_ok=True)
    for path, target in picked:
        api.upload_file(path_or_fileobj=str(path), path_in_repo=target, repo_id=args.push)
        print(f"uploaded {target} to {args.push}")
    for path in {out, Path(f"{out}_gguf")}:  # the merged weights are large; the Hub has them
        shutil.rmtree(path, ignore_errors=True)


def export_saved(name: str, args) -> None:
    """Export GGUFs from an adapter already saved in --out (no training)."""
    from unsloth import FastLanguageModel

    if not (args.out / "adapter_config.json").exists():
        raise SystemExit(f"no adapter in {args.out}; train this arm first")
    model, tokenizer = FastLanguageModel.from_pretrained(
        str(args.out), max_seq_length=config.MAX_SEQ_LEN, load_in_4bit=True
    )
    export_gguf(model, tokenizer, name, args)


if __name__ == "__main__":
    main()
