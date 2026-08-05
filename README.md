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
- greedy decoding, temperature 0, bit-exact reproducible on a fixed GPU type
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

## External links

- Paper: Verbalizable Representations Form a Global Workspace in Language
  Models (Anthropic, Transformer Circuits, July 2026)
- Course and Homework Zero: https://boazbk.github.io/mltheoryseminar/hw0-2026/
- Model: https://huggingface.co/Qwen/Qwen3-4B
- Datasets: `openai/gsm8k`, `HuggingFaceH4/MATH-500`,
  `HuggingFaceH4/aime_2024`, `Salesforce/wikitext` (all on Hugging Face)

## Prompts

Both conditions use the same chat template with `enable_thinking=False`, and
end with the same answer-format instruction so one parser serves every cell.
Defined in `scripts/04_run_experiment.py`:

- direct: `"Give only the final answer. Do not show any working. End your
  response with: The answer is \\boxed{...}"`
- chain of thought: `"Think step by step, then give the final answer. End your
  response with: The answer is \\boxed{...}"`

Each is appended to the problem text as `f"{question}\n\n{INSTRUCTION}"`.

## Reproducing

Environment:

```bash
python -m venv $ENV && source $ENV/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate datasets numpy pandas matplotlib
export HF_HOME=/path/to/hf_cache
```

Validation first:

```bash
python scripts/00_validate_hooks.py      # hooks read and write the residual stream
python scripts/01_check_thinking_mode.py # what enable_thinking does to the template
```

Calibration:

```bash
sbatch slurm/calibrate.sh     # band sweep -> results/calibration_late.json
sbatch slurm/calibrate_k.sh   # k sweep at L24-31 -> results/calibration_k.json
```

Note: `results/calibration.json` came from an earlier band list that was
overwritten in `02_calibrate_bands.py` before the second sweep. The committed script takes a --bands argument, so both sweeps are reproducible: sweep 1 with --bands 22-25,19-24,20-27,17-26,18-29,21-30,16-31,24-31,15-28,14-33,12-35,10-35 and sweep 2 with --bands 26-29,28-31,30-33,32-35,26-31,28-33,24-27,25-30,27-32,29-34,24-31,26-35. Both output files are in the
repository; see the band-selection section of the report.

Main grid, both bands:

```bash
for DS in gsm8k math500 aime; do
  sbatch --job-name=hw0_${DS}     slurm/main_run.sh $DS 24 31
  sbatch --job-name=hw0_${DS}_L29 slurm/main_run.sh $DS 29 34   # AIME: L24-31 only
done
```

Direct condition at a workable token budget (the 48-token default in
`main_run.sh` truncated almost every direct response; see the report):

```bash
sbatch --job-name=hw0_gsm8k_dir slurm/direct_rerun.sh gsm8k     # L24-31, cap 512
sbatch --job-name=hw0_math_dir  slurm/direct_rerun.sh math500
sbatch --job-name=hw0_gsm8k_d29 slurm/direct_band.sh gsm8k 29 34
sbatch --job-name=hw0_math_d29  slurm/direct_band.sh math500 29 34
```

Larger budget runs:

```bash
sbatch --job-name=hw0_gsm8k_big slurm/cot_bigcap.sh gsm8k jspace
sbatch --job-name=hw0_math_big  slurm/cot_bigcap.sh math500 clean jspace
sbatch --job-name=hw0_aime_dir  slurm/aime_rerun.sh direct 512
sbatch --job-name=hw0_aime_cot  slurm/aime_rerun.sh cot 2048
```

## Matched-strength experiment (report section 5)

The with-exclusion k sweep at L24-31, and the behavioural cell at the k whose
wikitext agreement matches L29-34:

```bash
for K in 14 18 24 30 40 50 60 70; do
  python scripts/02_calibrate_bands.py --k $K --out results/calib_excl_k$K.json
done
python scripts/04_run_experiment.py --dataset gsm8k --prompt cot \
  --ablation jspace --lo 24 --hi 31 --k 50 --n 100 --max_new 512 \
  --out results/gsm8k_cot_jspace_k50_L24-31.jsonl
python scripts/13_degeneracy.py
```

Note: `02_calibrate_bands.py` reproduces the k sweep with `--k` and the band
sweeps with `--bands` (lists above). Section 4's L24-31 row uses the sweep-1
value; sweep 2 also contains L24-31 and may differ slightly given the cross-GPU
noise floor. `results/calibration.json` and `results/calibration_late.json` are the
committed outputs of those earlier sweeps.

## Regenerating each table and figure in the report

| report artifact | command |
|---|---|
| Section 4 calibration table | `results/calibration.json`, `results/calibration_late.json` |
| Section 2 exclusion-rule figures (0.435 vs 0.635) | `results/calibration_k.json` |
| Section 4 main result table, CoT rows (L29-34) | `BAND=L29-34 python scripts/05_analyse.py` |
| Section 4 direct-condition rows | `python scripts/07_rerun_summary.py` (the cap512 reruns; `05` skips `*cap*` files, so its direct rows are the retracted 48-token run) |
| Section 4 truncation and boxed-answer figures | `BAND=L29-34 python scripts/06_diagnostics.py` |
| Section 4 cap512 / cap2048 tables | `python scripts/07_rerun_summary.py` |
| Section 4 H1 protection and exposure table | `python scripts/10_h1_analysis.py` |
| Section 4 answer-production decomposition | `python scripts/10_h1_analysis.py` |
| figures/fig1_main_effect.png, fig2_band_comparison.png | `python scripts/08_plots.py` |
| Section 5 matched-strength table | `results/calib_excl_k*.json` + the k=50 run above |
| Section 4 degeneracy table | `python scripts/13_degeneracy.py` |
| report.pdf | `pandoc REPORT.md -o report.pdf --pdf-engine=xelatex -H compact.tex -V fontsize=10pt` |

Cross-checks:

```bash
python scripts/09_validate.py     # report claims vs raw data
python scripts/11_final_check.py  # pre-submission gate, exits nonzero on failure
```

## Scripts

| file | what it does |
|---|---|
| `00_validate_hooks.py` | proves a forward hook can read and write the residual stream and that the edit changes the logits |
| `01_check_thinking_mode.py` | shows what `enable_thinking` does to the chat template |
| `02_calibrate_bands.py` | band sweep, top-1 agreement on wikitext, with the exclusion rule |
| `04_run_experiment.py` | one cell of the grid; incremental JSONL, resumes on restart |
| `05_analyse.py` | accuracy, Wilson intervals, drops, sanity checks (skips cap reruns) |
| `06_diagnostics.py` | parse and truncation rates recomputed from stored responses |
| `07_rerun_summary.py` | summarises the cap512 and cap2048 cells, cap inferred from filename |
| `08_plots.py` | both report figures |
| `09_validate.py` | recomputes report claims from raw data |
| `10_h1_analysis.py` | protection, exposure adjustment, answer-production decomposition |
| `13_degeneracy.py` | repetition-loop detection in stored response tails |
| `11_final_check.py` | pre-submission gate over deliverables, claims, git state |
| `12_calibrate_k.py` | k sweep at L24-31 without the exclusion rule |

There is no `03_*.py`: a control-norm diagnostic was written and never run, and
is not part of the reported work.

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

## Notes for re-execution

**Results filename convention.** The analysis scripts depend on this; a
different --out will make them report MISSING with no explanation.

```
{dataset}_{prompt}_{ablation}[_cap{N}][_k{K}]_L{lo}-{hi}.jsonl
```

Scripts 08, 09, 10 and 13 construct these paths literally. Scripts 05, 06 and
07 glob on the band suffix and on the substrings "cap" and "_k".

**The validators check the committed results, not a rebuild.**
09_validate.py asserts to a tolerance of 0.001-0.002 and 11_final_check.py to
0.0005. Generation is not reproducible across GPU types (see report section 5:
the same computation returned 0.53 and 0.55 on MATH-500 CoT), so a re-run on
different hardware lands near the committed numbers but not on them, and these
gates will report MISMATCH. That is the documented noise floor, not a failure.

**Without slurm.** The slurm/*.sh wrappers are thin sbatch shells around the
same python invocations. Equivalent for the main grid:

```bash
for DS in gsm8k math500; do
  for PR in direct cot; do
    for AB in clean jspace random; do
      python scripts/04_run_experiment.py --dataset $DS --prompt $PR \
        --ablation $AB --lo 29 --hi 34 --n 100 \
        --out results/${DS}_${PR}_${AB}_L29-34.jsonl
    done
  done
done
```

Swap --lo 24 --hi 31 for the other band. The direct reruns and the
large-budget runs need a matching filename as well as the flag: --max_new 512
with _cap512_ in --out for the direct reruns, and --max_new 2048 with _cap2048_
for the 2048 cells (GSM8K CoT jspace, MATH-500 CoT clean and jspace, AIME CoT).
Left as-is the loop above reproduces the retracted 48-token direct condition,
since --max_new defaults to 48 for the direct prompt. AIME is --n 30, L24-31
only.

**Calibration sweep 1** (sweep 2 is what slurm/calibrate.sh runs by default):

```bash
python scripts/02_calibrate_bands.py \
  --bands 22-25,19-24,20-27,17-26,18-29,21-30,16-31,24-31,15-28,14-33,12-35,10-35 \
  --out results/calibration.json
```

**Repository layout.** scripts/ analysis and experiment code, slurm/ job
wrappers and job logs, results/ raw JSONL and calibration JSON, figures/
report figures, logs/ setup validation output (including
01_thinking_mode.txt, cited in report section 2).

**Compute.** Roughly 35-40 GPU-hours in total on a single A40-class GPU, most
of it in the main grid and the large-budget reruns. Ablated generation costs
two forward passes per token because the exclusion rule needs the clean
model's predictions at every position.

**Noise floor** (report section 5) comes from comparing
results/math500_cot_clean_L24-31.jsonl against
results/math500_cot_clean_L29-34.jsonl - the same computation at two bands.
