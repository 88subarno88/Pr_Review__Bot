"""Every knob in one place. Be ready to justify each value in an interview."""

from pathlib import Path

from review.backends import GEMINI_MODEL  # noqa: F401  (one definition, in the bot)
from review.prompting import LOCAL_SYSTEM_PROMPT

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
# Bookkeeping only; neither changes what is learned. v1 checked val loss every 50
# steps on 142 rows; v2's val split is 1,165 rows (~2 min a check) and a run is
# ~2,500 steps, so check and save every 250, which keeps a Colab disconnect cheap.
EVAL_STEPS = 250
SAVE_STEPS = 250


# The prompt v1 was trained with; training, eval and the bot all read it from here.
SYSTEM_PROMPT = LOCAL_SYSTEM_PROMPT

# paths/serving
ADAPTER_DIR = "adapters/r16"
RESULTS_DIR = "results"
OLLAMA_MODEL = "pr-reviewer"
