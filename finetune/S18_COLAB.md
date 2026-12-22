# S18 on Colab: training the ablation arms

Ten arms, each changing one thing from the reference (`finetune/src/arms.py`).
All train for 1 epoch on a free Colab T4. Times are estimates from v1.1
(2.4 s a step), plus about 10 minutes to export each GGUF.

| Session | Arms | Rows | Time |
|---|---|---|---|
| 1 | `ref` (also exports Q8_0), `r8`, `r32` | 9,950 each | ~3 h |
| 2 | `attention`, `data-actionable`, `data-changed`, `size-25`, `size-50` | 9,950 / 3,560 / 5,752 / 2,488 / 4,975 | ~2½ h |
| 3 | `base-1.5b`, `base-7b` | 9,950 each | ~3½ h |

The epochs arm is v1.1 itself (the same recipe for 2 epochs), so it needs no run.

## Once

1. On [Hugging Face](https://huggingface.co), make a **write** token
   (Settings → Access Tokens).
2. In Colab, open the key icon (Secrets) and add `HF_TOKEN`, with notebook
   access on.
3. Optional: a [Weights & Biases](https://wandb.ai) API key as `WANDB_API_KEY`,
   for live charts. Without it, add nothing: each arm's losses are saved to
   `log_history.json` either way, and the ablations page plots those.

## Each session

Open [the notebook](https://colab.research.google.com/github/88subarno88/Pr_Review__Bot/blob/s18-finetune-v2/finetune/S18_colab.ipynb) (the same cells), or paste these. Runtime → Change runtime type → **T4 GPU**.

```python
# 1. setup: Drive keeps checkpoints and adapters across disconnects
from google.colab import drive, userdata
import os

drive.mount("/content/drive")
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
try:  # optional
    os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
    WANDB = "--wandb"
except Exception:
    WANDB = ""
```

```python
!git clone -b s18-finetune-v2 https://github.com/88subarno88/Pr_Review__Bot
%cd Pr_Review__Bot
!pip install -q -r finetune/requirements.txt && pip install -q --no-deps -e .
```

```python
# 2. one cell per arm; change ARM and run it again for the next one
ARM = "ref"
QUANT = "q4_k_m q8_0" if ARM == "ref" else "q4_k_m"
!python finetune/src/train.py --arm {ARM} --out /content/drive/MyDrive/s18/{ARM} \
    {WANDB} --gguf --quant {QUANT} --gguf-dir /content/gguf \
    --push Ssubarno/pr-reviewer-ablations
```

The last lines should say `uploaded <arm>.Q4_K_M.gguf`. The GGUFs go to a
**private** Hub repo; Drive keeps only the adapter, `arm.json` and
`log_history.json` (a few hundred MB in all).

**If Colab disconnects**, run cell 1 and the clone cell again, then the arm's
cell with `--resume` added. It continues from the last checkpoint (every 250
steps) and, with W&B, the same W&B run.

Run a smoke test first if anything in the setup changed:
`--arm size-25 --max-steps 20` with no `--push`.

## When all ten are done

Tell Claude. It downloads the GGUFs one at a time, evaluates each locally (the
seeded suite, 3 runs, classified by `qwen2.5:7b` as in S8), and deletes it
before the next. It also reads `log_history.json` from
`MyDrive/s18/<arm>/`, so share that folder or download it to
`finetune/results/s18/`.
