# Appendix — CS 2881R Homework Zero

Supporting detail for `report.pdf`. The main report is deliberately short; this
file carries the process narrative, the full calibration data, and the errors I
made along the way.

## 2. Experiment design

Three factors: dataset (GSM8K, MATH-500, AIME), prompting (direct, chain of
thought), ablation (clean, J-space, random control). 18 cells at each of two layer bands, plus reruns at larger token budgets:
roughly 4,000 generations in total, each ablated one costing two forward
passes (the exclusion rule needs the clean model's predictions at every
position).

**Ablation.** At each generated position, across a layer band, score every
vocabulary direction against the residual stream, take the top k=10 excluding
any token in the clean model's top-10 next-token predictions at that position,
and project those directions out. Only generated positions are ablated, not
the prompt. The exclusion rule requires a clean forward pass alongside the
ablated one at every step, roughly doubling compute.

**Control.** Ten *random vocabulary directions* rather than random noise, same
layers, same k, same seed -- so the only difference is whether the directions
are the active ones.

**Choosing the layer band, and how that choice went wrong.** The paper's
bands are for a model with 88+ layers; Qwen3-4B has 36, so they do not
transfer. I wanted to avoid choosing a band by which one damaged math accuracy
most, since that would largely guarantee the result. So I pre-registered a
rule: sweep candidate bands on wikitext, with no math involved, measure top-1
agreement with the clean model, and take the three bands closest to the
paper's reported strengths of 0.87, 0.75 and 0.65.

That rule failed, and I did not follow it. No band in either sweep reached
0.87. The second sweep returned the same band (L24-27) for both the 0.87 and
0.75 targets because nothing was close to either. The bands the rule did
select sat mid-network, where the paper states the logit lens is a poor proxy
for the J-lens, so they were the wrong bands for a logit-lens implementation.

I therefore switched criterion after seeing the calibration output, and chose
bands by selectivity instead: how much more J-space ablation degraded top-1
agreement than the random control at the same band. That is still measured on
wikitext and still involves no math data, so it does not select for my
hypothesis. But it is a post-hoc substitution and I am flagging it as one. The
committed `results/calibration.json` and `results/calibration_late.json`
contain `picks` blocks naming bands I did not use; this paragraph is the
explanation.

Two consequences worth stating. L29-34 sits at 0.515 agreement, which is a
stronger perturbation than the heaviest setting the paper characterises
(0.65), so my main condition is outside the range they describe. And the
calibration table in section 4 is stitched from two sweeps: L17-26 and L24-31
come from the first, L29-34 from the second. The band list in
`02_calibrate_bands.py` was overwritten between the two runs, but the script now
takes a --bands argument, so both sweeps are reproducible; the exact band lists
are in README.md. Both output files are in the repository.

**How much the exclusion rule matters.** A later sweep over k at L24-31
without the exclusion rule gives 0.435 agreement at k=10, against 0.635 with
it. Skipping the ten directions the clean model was about to emit is therefore
doing a large amount of work: it protects the model's immediate output far
more than the k=10 ablation itself removes. Reported in
`results/calibration_k.json`.

**Thinking mode.** Qwen3-4B defaults to thinking ON. Left alone, the model
would reason inside a `<think>` block in the "direct" condition and the central
comparison would be meaningless. Disabled for all runs; the difference between
conditions comes only from the prompt.

## 3. Experimental details

Qwen3-4B, greedy decoding, bf16, one GPU per job on Oscar. Bands L24-31 (main)
and L29-34 (stronger). k=10. Datasets: `openai/gsm8k[main/test]` (100),
`HuggingFaceH4/MATH-500[test]` (100), `HuggingFaceH4/aime_2024[train]` (all 30,
AIME I+II 2024). Calibration text: `Salesforce/wikitext[wikitext-103-raw-v1/test]`.
Full settings and reproduction steps in `README.md`.

Before running anything I verified the hooks: the forward pass is bit-exact reproducible on a fixed GPU type, the projection is actually removed (residual 1.9e-05, bf16
rounding), and the modified tensor is consumed by later layers (logits move by
3.2). That last check matters -- a hook whose return value is silently ignored
produces a clean-looking experiment that measures nothing.

## 4. Experimental results

**Calibration (wikitext, no math involved).** Selectivity - how much more
J-space ablation degrades top-1 agreement than the random control - rises
sharply toward the end of the model:

| band | J-space agreement | random | ratio = (1-J)/(1-random) |
|---|---|---|---|
| L17-26 | 0.724 | 0.753 | 1.12x |
| L24-31 | 0.635 | 0.802 | 1.84x |
| L29-34 | 0.515 | 0.849 | **3.22x** |

![main effect](figures/fig1_main_effect.png)

**Main result, band L29-34** (n=100, Wilson 95% CI, 512-token budget):

| dataset | prompt | clean | J-space | random |
|---|---|---|---|---|
| GSM8K | CoT | 0.920 | **0.410** [.319,.508] | 0.940 |
| GSM8K | direct | 0.920 | **0.730** [.636,.807] | 0.910 |
| MATH-500 | CoT | 0.550 | **0.100** [.055,.174] | 0.550 |
| MATH-500 | direct | 0.570 | **0.310** [.228,.406] | 0.610 |

The random control never moves accuracy: all four control cells sit inside the
clean confidence interval. J-space ablation at the same layers with the same k
cuts accuracy by half or more.

![band comparison](figures/fig2_band_comparison.png)

**Location matters, magnitude does not** (heavily qualified in report section 5; the specific-magnitude component is 3.3x larger at L29-34). At L24-31 the same procedure leaves
GSM8K CoT untouched at 0.920, with a mean KL of 0.426 against 0.420 at L29-34.
Nearly identical perturbation size, completely different behavioural effect.

**What the ablation actually breaks.** Decomposing accuracy into whether the
model produced an answer at all, and whether that answer was right:

| cell (L29-34) | accuracy | produced an answer | accuracy given an answer |
|---|---|---|---|
| MATH-500 CoT clean | 0.550 | 58% | 0.897 |
| MATH-500 CoT J-space | 0.100 | 10% | **0.900** |
| GSM8K CoT clean | 0.920 | 99% | 0.929 |
| GSM8K CoT J-space | 0.410 | 46% | 0.848 |

On MATH-500 the accuracy of finished responses is unchanged. The entire drop
comes from the model failing to produce an answer within the token budget.
GSM8K shows the same pattern plus a smaller genuine degradation (0.929 to
0.848). Ablated runs also get longer without converging: 267 to 374 tokens on
GSM8K, 398 to 487 on MATH-500, with truncation rising from 1% to 55%.

**H1: chain of thought was more vulnerable, not less.**

| dataset (L29-34) | drop, direct | drop, CoT | protection |
|---|---|---|---|
| GSM8K | 0.190 | 0.510 | **-0.320** |
| MATH-500 | 0.260 | 0.450 | **-0.190** |

Chain of thought also produces roughly twice as many tokens, so it undergoes
roughly twice as many ablation events. Normalising damage by generated tokens
removes almost all of the difference: 0.111 vs 0.136 per 100 tokens on GSM8K
(-0.025) and 0.077 vs 0.092 on MATH-500 (-0.015).

**The direct condition is not direct.** Instructed to give only the final
answer, Qwen3-4B reasons anyway, using 120 tokens against 267 for the explicit
chain-of-thought prompt, and scoring identically when clean (0.920 both). The
manipulation is therefore short reasoning against long reasoning, not
scratchpad on against off.

My first run capped the direct condition at 48 tokens, assuming compliance.
98% of GSM8K direct responses hit that cap mid-sentence and the resulting 7%
accuracy was truncation, not inability. One was scored correct because the
fallback parser found an intermediate value in cut-off arithmetic. I found
this by recomputing parse and truncation rates from stored responses instead
of trusting the first accuracy table.

**AIME is unusable.** At a 2048-token budget, clean accuracy is 2/30 and
50-77% of responses still hit the cap. The zeros confound difficulty with
truncation.

**Does a larger budget rescue it? No.** Re-running chain of thought at a
2048-token budget, band L29-34:

| cell | acc @512 | acc @2048 | mean tokens @2048 | trunc% @2048 |
|---|---|---|---|---|
| GSM8K J-space | 0.410 | 0.400 | 1316 | 60% |
| MATH-500 J-space | 0.100 | 0.130 | 1829 | 88% |
| MATH-500 clean | 0.550 | **0.760** | 642 | 6% |

The ablated model consumes almost the whole larger budget and does not
recover. The clean model does: MATH-500 rises from 0.550 to 0.760 with
truncation falling from 43% to 6%. So the extra budget helps an intact model
substantially and an ablated one not at all.

With both conditions at 2048 tokens, the fair comparison on MATH-500 is 0.760
clean against 0.130 ablated, a drop of 0.630. My 512-token numbers understated
the effect because the clean baseline was itself budget-limited.

Among responses that do produce an answer, the ablated model is not less
accurate: 0.975 against 0.929 on GSM8K, and 0.833 against 0.809 on MATH-500.

## 5. Analysis of results

All conclusions are in `REPORT.md` section 5, which supersedes any analysis
previously in this file. This appendix carries process narrative, calibration
data and errors only. Where an earlier draft here stated the core dissociation
"replicates" or the location-versus-magnitude question was "unresolved", the
report's wording is the current position.

## Detail relocated from the report

**Figure 2 (band comparison).** Removed from the report for length; the
matched-strength table in report section 5 makes the same comparison more
rigorously, since it holds strength fixed rather than relying on mean KL.
The figure remains at `figures/fig2_band_comparison.png`.

**The 48-token cap.** The first run of the direct condition used a 48-token
budget on the assumption the model would comply with "give only the final
answer". It does not. 98% of GSM8K direct responses hit the cap mid-sentence
and the 7% accuracy that produced was an artifact. One response was even
scored correct because the fallback parser picked up an intermediate value
from cut-off arithmetic. Recomputing parse and truncation rates from stored
responses is what surfaced it, and it is why `scripts/06_diagnostics.py`
exists.

**Further limitations.** `boxed%` is computed from a stored 1500-character
tail while accuracy uses the full response, so the decomposition columns do
not multiply exactly. The calibration hook ablates every position in a chunk
while the experiment hook ablates single generated positions, so the absolute
agreement figures characterise a slightly different intervention from the one
that produced the accuracy numbers; both bands are calibrated identically, so
the comparison between them is unaffected. DESIGN.md pre-registered a 32-token
direct cap; 48 was used. Mean KL is KL(clean || ablated).
