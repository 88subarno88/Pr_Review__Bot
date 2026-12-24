# Data, training and serving

How the local models were built: the dataset, the QLoRA runs, the S18 ablations, distillation and the router (S19), and serving with Ollama. Back to the [README](../README.md).

## Pipeline

```mermaid
flowchart TB
    subgraph DATA["1 · Dataset"]
        direction LR
        A["GitHub review comments<br/><br/>14 repos, 6 languages"] --> B["build_dataset.py<br/><br/>filter, dedup, split by PR"]
        B --> C["train 1142<br/>val 142<br/>test 142 (held out)"]
    end

    subgraph TRAIN["2 · QLoRA fine-tune"]
        direction LR
        D["Qwen2.5-Coder-3B<br/><br/>r=16, alpha=32<br/>2 epochs · Unsloth"] --> E["LoRA adapter<br/><br/>0.96% of params<br/>Colab T4 · ~20 min"]
    end

    subgraph SERVE["3 · Local serving"]
        direction LR
        F["export GGUF<br/><br/>Q4_K_M · ~1.9 GB"] --> G["ollama create pr-reviewer<br/><br/>RTX 4050 · 6 GB<br/>~1–2 s / hunk"]
    end

    DATA --> TRAIN --> SERVE

    classDef dataNode fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d1b2a;
    classDef trainNode fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#0d1b2a;
    classDef serveNode fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#0d1b2a;

    class A,B,C dataNode;
    class D,E trainNode;
    class F,G serveNode;

    style DATA fill:#f7fbff,stroke:#90caf9,stroke-width:1px,color:#1565c0;
    style TRAIN fill:#f6fcf6,stroke:#a5d6a7,stroke-width:1px,color:#2e7d32;
    style SERVE fill:#fffaf3,stroke:#ffcc80,stroke-width:1px,color:#e65100;
```

## The dataset

Source: the GitHub review-comments API
(`GET /repos/{owner}/{repo}/pulls/comments`). Each comment gives a `diff_hunk`
(the code) and a `body` (the reviewer's note): an input/output pair for
fine-tuning.

### v2 (current)

13,249 comments from 14 permissively licensed repos in six languages (django,
pandas, scikit-learn, transformers, react, next.js, vscode, TypeScript,
kubernetes, prometheus, rust, tokio, ruff, kafka). Full details, with the filter
funnel, are in the [data card](../finetune/data/DATA_CARD.md).

- **Every row keeps its provenance:** repo, PR, path, comment id, commits,
  lines and date.
- **Split by PR**, with near-duplicate hunks (MinHash) and prefix hunks kept in
  the same split. The check reports 0 shared PRs, 0 prefix overlaps and 0
  near-duplicate overlaps.
- **One whole repo (prometheus) is held out** as an out-of-distribution test.
- Each row is labelled with a comment type (bug, security, performance, design,
  style, question, nit) by a local 7B model. It also records whether GitHub saw
  the commented code change afterwards. Neither is used to filter yet.
- Comments keep their line breaks, and code in them (```` ```suggestion ````
  blocks) is kept exactly.

| Split | Rows | PRs |
|---|---|---|
| train | 9,950 | 4,015 |
| val | 1,165 | 483 |
| test | 1,134 | 464 |
| test_ood (prometheus) | 1,000 | 423 |

### v1 (kept for the record)

1,426 comments from react, next.js and pytorch, split 1,142 / 142 / 142 at random
by row, so comments on the same hunk landed in both train and test. The v1 model
was trained on it; it lives in `finetune/data/v1/`.

## Training

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-Coder-3B-Instruct` |
| Method | QLoRA (4-bit) via Unsloth |
| LoRA rank / alpha | 16 / 32 |
| Target modules | q, k, v, o, gate, up, down proj |
| Epochs | 2 (286 steps) |
| Batch / grad-accum | 2 × 4 (effective 8) |
| Learning rate | 2e-4, linear |
| Hardware | Google Colab T4 (~20 min) |
| Trainable params | 29.9M / 3.12B (0.96%) |

Data was formatted with Qwen2.5's chat template (system prompt + diff + comment).
Loss over training:

| Step | Training loss | Validation loss |
|------|---------------|-----------------|
| 50   | 1.476         | 1.437           |
| 100  | 1.458         | 1.391           |
| 150  | 1.310         | 1.364           |
| 200  | 1.223         | 1.353           |
| 250  | 1.231         | 1.345           |

Validation loss dropped through both epochs, so the model did not overfit.

### v1.1 (dataset v2)

The same settings on dataset v2: 9,950 training and 1,165 validation comments,
one example per row (packing off, as in v1). 2,488 steps, 98 minutes on a Colab
T4, checkpoints every 250 steps.

| Step | Epoch | Validation loss |
|------|-------|-----------------|
| 250  | 0.2   | 2.539           |
| 500  | 0.4   | 2.508           |
| 750  | 0.6   | 2.493           |
| 1000 | 0.8   | 2.475           |
| 1250 | 1.0   | **2.458**       |
| 1500 | 1.2   | 2.520           |
| 2000 | 1.6   | 2.514           |
| 2488 | 2.0   | 2.512           |

Final training loss 2.346. Validation loss was lowest at the end of epoch 1 and
rose in epoch 2 while training loss kept falling (to about 2.0): mild
overfitting. The served model is the final one (step 2,488). The loss is higher
than v1's because v2's comments are longer and more varied, so the two are not
comparable.

### Ablations (S18)

Ten arms, one factor changed at a time (rank 8/16/32, attention-only layers,
actionable-only or acted-on-only comments, 25/50/100% of the data, 1.5B/3B/7B
base), each trained once for 1 epoch and run three times on the seeded suite.
No arm beats its untuned base model on the seeded bugs, and a larger base loses
more to fine-tuning (7B: F1 0.82 untuned, 0.40 tuned). Training on actionable
comments only is the one change that raises recall over the reference (+0.05);
rank, layers and data size are within noise, and a Q8_0 base scores the same as
Q4_K_M at 1.5x the memory. Full tables, intervals and the
data-size chart: [docs/ablations.md](ablations.md).

### Distillation and the router (S19)

Human review comments teach the 3B to write like a reviewer, not to find bugs
(S18). So S19 trains it on a teacher's comments instead:

1. **Teacher:** untuned Qwen2.5-Coder-7B (Apache 2.0) reviews all 11,115 train
   and val hunks (`finetune/data/distill.py`). Its free-text comments find more
   seeded bugs (recall 0.75) than its JSON findings (0.57), so the students learn
   the free text.
2. **Labels:** `qwen2.5:7b` tags each teacher comment with a bug type, or none
   (430 of 9,950 train comments name a bug).
3. **Students** (3B, 1 epoch, one Kaggle run, `finetune/S19_kaggle.ipynb`):
   `distill` on every teacher comment, `distill-bugs` on the bug comments only.

| Model (seeded suite, 3 runs) | Recall | Precision | F1 |
|---|---|---|---|
| 3B untuned | 0.67 [0.61, 0.73] | 0.87 | 0.76 |
| 3B `distill` | 0.66 [0.59, 0.72] | 0.91 | 0.76 |
| 3B `distill-bugs` | **0.73 [0.67, 0.78]** | 0.90 | 0.80 |
| 7B teacher (untuned) | 0.75 [0.69, 0.81] | 0.91 | 0.82 |
| Claude Haiku (whole PR) | 0.90 [0.86, 0.94] | 0.73 | 0.81 |

`distill-bugs` is the first fine-tune that beats the untuned 3B (+0.06 recall,
paired p 0.016). It reaches 97% of the teacher's recall at the 3B's size and
speed (0.4 s per hunk). Training on every teacher comment changes nothing.

**Router** (`review/router.py`): review with the local student first, and send
the PR to the frontier model only when the student is unsure. The bot measures
how unsure the student is by the mean token log-probability of its replies. On
the seeded suite, escalating the 40% least-confident PRs to Haiku gives recall
0.86 [0.82, 0.90], against 0.90 for Haiku alone, at 58% lower cost ($0.0004 per
PR). The paired difference there (-0.04, p 0.066) is not significant, but it is
not shown to be zero either. Escalating 30% costs 68% less, but recall falls
0.07 (p 0.006).

![Recall against $ per PR as the escalated share grows](router.svg)

Log-probability, rerun agreement and a logistic model on diff size rank the
student's failures about equally well (AUROC 0.63–0.67). Each one clearly beats
random escalation. Full tables: [docs/router.md](router.md).

## Serving

The adapter was exported to GGUF (`Q4_K_M`, ~1.9 GB) and loaded into Ollama
(`finetune/Modelfile`):

```bash
ollama create pr-reviewer -f Modelfile
ollama create pr-reviewer-v1.1 -f Modelfile.v1.1   # v1.1
```

The Modelfile sets no prompt of its own. The bot and the eval send Ollama a
complete raw prompt from `review/prompting.py`: the system prompt, the diff and
the chat template the model was trained with. Tests check this against the
model's own chat template, so training and serving can't drift apart.

Runs on a 6 GB GPU, ~1–2 seconds per hunk.

Example on a held-out diff. Given a query built by string concatenation, the
model returns a parameterized fix:

> ```suggestion
> from sqlalchemy import text
> def get_user(id):
>     return db.query(text("SELECT * FROM users WHERE id = :id"), {"id": id})
> ```

## Reproduce the whole pipeline

```bash
# 0. environment (https://docs.astral.sh/uv)
uv sync --group eval && source .venv/bin/activate

# 1. build dataset v2 (needs GITHUB_TOKEN; labelling needs Ollama with qwen2.5:7b)
cd finetune && python data/fetch_comments.py && python data/build_dataset.py
python data/label_comments.py

# 2. train on a GPU (Colab T4 works; setup steps are at the top of train.py)
python src/train.py --out adapters/v1.1 --gguf

# 3. serve
ollama create pr-reviewer -f Modelfile

# 4. evaluate (see eval/README.md; needs a clean working tree)
cd .. && make reproduce     # rebuild the tables from the committed runs
make baseline               # or re-run everything: Ollama, plus Claude Code for Haiku

# 5. run the bot
BACKEND=local REPO_NAME=owner/repo PR_NUMBER=N python -m review
```
