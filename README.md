# CS 2881R Homework Zero — J-space ablation and chain of thought

Testing how J-space ablation interacts with external chain of thought on
Qwen3-4B, across three difficulty levels.

Pre-registered hypothesis: `HYPOTHESIS.md` (committed before any runs).
Experiment design: `DESIGN.md`. Write-up: `REPORT.md`.

## What this does

At every generated token position, across a band of layers, the top-k
directions the model is most strongly "leaning toward saying" are projected
out of the residual stream. Tokens already in the clean model's top-10 next
token predictions are skipped, following the paper, so the ablation targets
internal reasoning rather than the answer the model was about to give.

Each problem is run three ways: clean, J-space ablated, and a random-direction
control at the same layers with the same k.

## Setup

Model: Qwen/Qwen3-4B (36 layers, hidden 2560, vocab 151936)

Datasets:
- GSM8K: `openai/gsm8k`, config `main`, split `test`, first 100
- MATH-500: `HuggingFaceH4/MATH-500`, split `test`, first 100
- AIME: `HuggingFaceH4/aime_2024`, split `train`, all 30 problems
  (AIME I + II 2024)
- Calibration text: `Salesforce/wikitext`, `wikitext-103-raw-v1`, split `test`

Problems are taken as the first N of each split rather than a random sample,
so the same items appear in every condition. Not random, and noted as a
limitation.

Environment: Python 3.13, torch 2.5.1+cu121, transformers 5.14.1,
datasets 5.0.0. Run on Brown's Oscar cluster, one GPU per job (A40 / mixed).

Settings:
- k = 10 directions ablated per position
- bands L24-31 (main) and L29-34 (stronger, from calibration)
- greedy decoding, temperature 0, bit-exact reproducible
- thinking mode disabled (`enable_thinking=False`) for every run
- max new tokens: 512 for chain of thought, 48 for direct in the first pass,
  512 for the direct rerun
- ablation applies to generated positions only, not the prompt

Note on transformers v5: decoder layer forward hooks receive a bare tensor,
not a tuple. `scripts/00_validate_hooks.py` checks this and asserts that the
modified tensor is actually consumed by later layers.

## The J-lens approximation

The paper's J-lens needs Jacobians averaged over roughly a thousand prompts,
which is outside the time budget here. The paper notes the logit lens captures
much of the same structure with lower reliability, and that the logit lens is
the J-lens with J set to the identity. So directions are scored by applying
the model's unembedding to the normalised residual stream. This is the largest
methodological compromise in the project.

The calibration sweep supports using it in late layers specifically:
selectivity (J-space damage relative to random damage) rises steadily toward
the end of the network, which is where the paper says the two lenses agree
most closely.

## Reproducing

```bash
python -m venv $ENV && source $ENV/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate datasets numpy pandas matplotlib
export HF_HOME=/path/to/hf_cache
```

Then, in order:

```bash
# 1. check hooks read and write the residual stream
python scripts/00_validate_hooks.py

# 2. confirm what the chat template does with thinking mode
python scripts/01_check_thinking_mode.py

# 3. calibrate layer bands on generic text (no math involved)
sbatch slurm/calibrate.sh

# 4. main grid: 3 datasets x 2 prompts x 3 ablation conditions
sbatch --job-name=hw0_gsm8k   slurm/main_run.sh gsm8k   24 31
sbatch --job-name=hw0_math500 slurm/main_run.sh math500 24 31
sbatch --job-name=hw0_aime    slurm/main_run.sh aime    24 31

# 5. direct condition rerun with a workable token budget
sbatch --job-name=hw0_gsm8k_dir slurm/direct_rerun.sh gsm8k
sbatch --job-name=hw0_math_dir  slurm/direct_rerun.sh math500

# 6. analysis
BAND=L24-31 python scripts/05_analyse.py
BAND=L24-31 python scripts/06_diagnostics.py
```

## Scripts

| file | what it does |
|---|---|
| `00_validate_hooks.py` | proves hooks read and write the residual stream; asserts the edit changes the output |
| `01_check_thinking_mode.py` | shows what `enable_thinking` actually does to the chat template |
| `02_calibrate_bands.py` | sweeps layer bands, measures top-1 agreement on wikitext |
| `04_run_experiment.py` | one cell of the grid; writes JSONL incrementally and resumes |
| `05_analyse.py` | accuracy, confidence intervals, protection, sanity checks |
| `06_diagnostics.py` | honest parse and truncation rates recomputed from stored responses |

## Output format

One JSONL row per problem, with the prediction, gold answer, whether it was
correct, tokens generated, mean KL between the clean and ablated next-token
distributions, and the tail of the response.

## Known limitations

- Logit-lens approximation instead of the full J-lens (above).
- The random control is not norm-matched. J-space directions align with the
  residual stream by construction, so they remove more of it. Part of the KL
  gap follows from that rather than from the directions being special. This
  weakens the selectivity claim but not the accuracy null.
- First run of the direct condition used a 48-token cap. 98% of GSM8K direct
  responses hit it, so those numbers reflect truncation rather than the
  model's ability to answer without working. Rerun at 512.
- All AIME chain-of-thought responses hit the 512-token cap in every
  condition, so AIME carries no usable signal here.
- Problems are the first N of each split, not a random sample.
- Only the last 1500 characters of each response are stored.
- Thinking mode is off, which lowers absolute accuracy relative to Qwen3-4B's
  published numbers. Deliberate: with it on, the direct condition would not be
  direct.
