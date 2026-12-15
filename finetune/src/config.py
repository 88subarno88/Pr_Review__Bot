"""Every knob in one place. Be ready to justify each value in an interview."""

from pathlib import Path

# finetune/, so data paths work from any working directory.
FINETUNE_DIR = Path(__file__).resolve().parents[1]

# model
MODEL_ID = "unsloth/Qwen2.5-Coder-3B-Instruct"  # code-pretrained, great for diffs
MAX_SEQ_LEN = 2048

# LoRA
LORA_R = 16
LORA_ALPHA = 32  # ~= 2 * r
LORA_DROPOUT = 0  # what the v1 adapter was trained with (adapter_config.json)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# training
LEARNING_RATE = 2e-4
EPOCHS = 2
BATCH_SIZE = 2
GRAD_ACCUM = 4  # effective batch = 8
WARMUP_RATIO = 0.03
SEED = 42


SYSTEM_PROMPT = (
    "You are a senior code reviewer. Given a single code diff hunk, write ONE "
    "concise, actionable review comment about the most important issue. "
    "No greetings, no preamble, no markdown headers."
)

# paths/serving
ADAPTER_DIR = "adapters/r16"
RESULTS_DIR = "results"
# Google retired gemini-2.5-flash on 2026-12-01 and serves this model instead.
# Keep in sync with GEMINI_MODEL in review/bot.py; a test checks.
GEMINI_MODEL = "gemini-3.5-flash-lite"
OLLAMA_MODEL = "pr-reviewer"
