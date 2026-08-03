# J-space ablation and chain of thought on Qwen3-4B

Om Nitin Patil -- CS 2881R Homework Zero
Code: https://github.com/ompatil-tech/cs2881-hw0

## 1. Hypothesis

Recorded in `HYPOTHESIS.md`, committed before any experiment ran.

The paper finds GSM8K solved with chain of thought is far more robust to
J-space ablation than the same problems answered directly, and reads this as
the model putting on the page what it would otherwise hold internally.

**H1.** The same pattern should appear on Qwen3-4B: ablation should hurt
direct answering more than chain of thought.

**H2.** That advantage should shrink as problems get harder (GSM8K >
MATH-500 > AIME). Writing steps down only replaces internal memory for the
parts that reach the page. On easy arithmetic that is nearly everything; on
hard problems much of what is held never gets written -- which approach was
picked, what was already ruled out -- so the page substitutes less well.

Measured as protection = (accuracy drop, direct) - (accuracy drop, CoT).

I pre-registered four outcomes that would count against this, including the
control damaging accuracy as much as the real ablation, and flagged floor
effects on AIME as a likely reason H2 might be untestable.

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
`02_calibrate_bands.py` was overwritten between the two runs, so the script as
committed reproduces only the second sweep. Both output files are in the
repository.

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

Before running anything I verified the hooks: the forward pass is bit-exact
reproducible, the projection is actually removed (residual 1.9e-05, bf16
rounding), and the modified tensor is consumed by later layers (logits move by
3.2). That last check matters -- a hook whose return value is silently ignored
produces a clean-looking experiment that measures nothing.

## 4. Results

**Calibration (wikitext, no math involved).** Selectivity - how much more
J-space ablation degrades top-1 agreement than the random control - rises
sharply toward the end of the model:

| band | J-space agreement | random | ratio |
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

**Location matters, magnitude does not.** At L24-31 the same procedure leaves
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

## 5. Analysis

**The paper's core dissociation replicates.** J-space ablation collapses chain-of-thought
performance while a random-direction ablation at the same layers, with the
same k, leaves it untouched. The mechanism is non-termination rather than
degraded arithmetic (below). This holds on a 4B open-weight model using only a
logit-lens approximation of the J-lens.

**Does location matter more than magnitude? Suggestive, not
established.** L24-31 and L29-34 perturb GSM8K chain of thought by
approximately the same mean KL (0.426 vs 0.420) with completely different
outcomes (0.920 vs 0.410). I initially read this as location mattering and
magnitude not. Three things weaken that reading. My own wikitext calibration
says L29-34 is the stronger perturbation (0.515 vs 0.635 agreement), which the
KL comparison does not reflect. Mean KL is confounded with response length:
once an ablated run locks into repetition, the clean teacher-forced reference
predicts the same token and per-position KL falls toward zero, dragging the
mean down over hundreds of positions - and L29-34 runs are 46% longer. And the
two bands differ in width as well as depth, so the comparison cannot separate
them.

The cleaner version of the same argument is on MATH-500, where the confound
runs the other way: J-space ablation measures KL 0.281 at L24-31 with accuracy
undamaged at 0.550, and KL 0.222 at L29-34 with accuracy destroyed at 0.100.
Lower measured perturbation, far more damage. That is harder to explain as
generic degradation, though it inherits the same length confound in reverse.

The decisive experiment would hold location fixed and match perturbation
strength by another route. I attempted this by sweeping k at L24-31, but
without the exclusion rule k=10 already yields 0.435 agreement, past L29-34's
0.515, so strength cannot be raised to match from below. I could not resolve
this within the time available and state it as unresolved.

It also vindicates the calibration procedure. I chose bands by top-1 agreement
on wikitext rather than by which band hurt math accuracy most, specifically to
avoid selecting for the result I wanted. Selectivity rose monotonically toward
late layers, which is independently what the paper predicts: the logit lens
agrees closely with the J-lens in late layers and diverges earlier.

**The failure mode is non-termination, not corrupted arithmetic.** I would
have written that ablation destroys reasoning. The decomposition says
otherwise. Among responses that finish, the ablated model is as accurate as
the clean one, and at a 2048-token budget slightly more so (0.975 vs 0.929 on
GSM8K). What breaks is the ability to bring a chain of reasoning to a close.

I considered that this might be an interaction with the token cap - the model
rambling but eventually arriving - and tested it by quadrupling the budget.
It is not. The ablated model spends 1316 and 1829 tokens without recovering,
while the same increase lifts clean MATH-500 accuracy from 0.550 to 0.760.
The extra room helps an intact model and does nothing for an ablated one.

The caveat on the conditional accuracy is that it conditions on an outcome the
treatment affects. Plausibly only the easiest problems complete under
ablation, so the figure describes a selected subset rather than estimating a
causal effect on answer quality.

**H1 is disconfirmed, then dissolves.** I predicted chain of thought would
protect against ablation. Raw protection is negative on both datasets. But I
pre-registered the reason this could happen: ablation fires at every generated
position, and chain of thought generates far more positions, so it absorbs far
more interference. Adjusting for exposure shrinks -0.320 to -0.025 and -0.190
to -0.015. The honest conclusion is that per ablated token there is no
detectable protection in either direction, and that my design could not
separate scratchpad use from ablation exposure.

**H2 was untestable.** It required a difficulty gradient and AIME produced no
usable data at any budget.

**Where I was wrong along the way.** With only L24-31 I concluded the model
was robust and that small per-item churn was greedy-decoding instability. Both
were artifacts of a band too weak to show any effect. A null under one
ablation strength means nothing until the ablation has been shown capable of
doing something.

**Remaining weaknesses.** The control is not norm-matched: J-space directions
align with the residual stream by construction and so remove more of it, and
part of the KL gap follows from magnitude rather than selectivity. The layer
comparison partly answers this, since matched KL produced opposite outcomes,
but a norm-matched control would settle it. The answer parser falls back to
the last number in the text when no boxed answer is present, which gives
truncated responses a free guess and, since ablated responses truncate more
often, biases measured damage downward. Problems are the first N of each split
rather than a random sample, and only the last 1500 characters of each
response are stored.

**What I would test next.** A norm-matched control. The paper's full task
battery, where classification and one-step recall should survive while
multi-hop reasoning collapses; if ablation broke everything equally on a 4B
model the reasoning-specific reading would weaken. And whether chain of
thought is re-read or merely shielded: the exclusion rule protects a token
only at the position it is emitted, so a value still held internally would be
ablated later. Editing an intermediate result in the context and seeing
whether the final answer follows the edit would decide it.
