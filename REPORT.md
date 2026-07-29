# J-space ablation and chain of thought on Qwen3-4B

Om Nitin Patil — CS 2881R Homework Zero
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
hard problems much of what is held never gets written — which approach was
picked, what was already ruled out — so the page substitutes less well.

Measured as protection = (accuracy drop, direct) − (accuracy drop, CoT).

I pre-registered four outcomes that would count against this, including the
control damaging accuracy as much as the real ablation, and flagged floor
effects on AIME as a likely reason H2 might be untestable.

## 2. Experiment design

Three factors: dataset (GSM8K, MATH-500, AIME), prompting (direct, chain of
thought), ablation (clean, J-space, random control). 18 cells, ~1,380
generations.

**Ablation.** At each generated position, across a layer band, score every
vocabulary direction against the residual stream, take the top k=10 excluding
any token in the clean model's top-10 next-token predictions at that position,
and project those directions out. Only generated positions are ablated, not
the prompt. The exclusion rule requires a clean forward pass alongside the
ablated one at every step, roughly doubling compute.

**Control.** Ten *random vocabulary directions* rather than random noise, same
layers, same k, same seed — so the only difference is whether the directions
are the active ones.

**Choosing the layer band.** The paper's bands are for a model with 88+
layers; Qwen3-4B has 36. Rather than picking a band by which one damaged math
accuracy most — which would largely guarantee the result — I calibrated on
wikitext, with no math involved, using the paper's own measure of ablation
strength (top-1 agreement with the clean model on ordinary text).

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
3.2). That last check matters — a hook whose return value is silently ignored
produces a clean-looking experiment that measures nothing.

## 4. Results

**Calibration (wikitext, no math involved).** Selectivity — how much more
J-space ablation degrades top-1 agreement than the random control — rises
sharply toward the end of the model:

| band | J-space agreement | random | ratio |
|---|---|---|---|
| L17-26 | 0.724 | 0.753 | 1.12x |
| L24-31 | 0.635 | 0.802 | 1.84x |
| L29-34 | 0.515 | 0.849 | **3.22x** |

![main effect](figures/fig1_main_effect.png)

**Main result — chain of thought, band L29-34** (Wilson 95% CI, n=100):

| dataset | clean | J-space | random |
|---|---|---|---|
| GSM8K | 0.920 [.850,.959] | **0.410** [.319,.508] | 0.940 [.875,.972] |
| MATH-500 | 0.550 [.452,.644] | **0.100** [.055,.174] | 0.550 [.452,.644] |

J-space ablation cuts GSM8K accuracy by more than half and MATH-500 by a
factor of five. The random control, at the same layers with the same k, does
nothing at all — both control cells sit inside the clean confidence interval.

![band comparison](figures/fig2_band_comparison.png)

**The same ablation at a weaker band does nothing:**

| GSM8K CoT | mean KL | accuracy |
|---|---|---|
| L24-31 | 0.426 | 0.920 |
| L29-34 | 0.420 | **0.410** |

Nearly identical perturbation magnitude, completely different behavioural
effect. Under ablation the model also generates longer without converging
(267 -> 374 tokens on GSM8K, 398 -> 487 on MATH-500).

**The direct condition does not exist on this model.** Instructed to "give
only the final answer", Qwen3-4B reasons anyway. With a workable token budget
(512), the direct prompt scores exactly the same as chain of thought:

| GSM8K, band L24-31 | clean acc | J-space acc | drop | mean tokens |
|---|---|---|---|---|
| direct prompt | 0.920 | 0.860 | 0.060 | 122 |
| CoT prompt | 0.920 | 0.920 | 0.000 | 267 |

So the manipulation is not scratchpad on/off but long reasoning vs short
reasoning. On MATH-500 the same comparison gives a drop of 0.000 vs 0.020.

My first run used a 48-token cap for the direct condition on the assumption
the model would comply. 98% of GSM8K direct responses hit it mid-sentence, and
the resulting 7% accuracy was truncation, not inability. One response was even
scored correct because the fallback parser found an intermediate value in cut
off arithmetic. I found this by recomputing parse and truncation rates from
stored responses rather than trusting the first accuracy table.

[PENDING: direct at 512 tokens, band L29-34 — protection at the band where
the effect actually appears]

**AIME is unusable.** At a 2048-token budget, clean accuracy is 2/30 and
50-77% of responses still hit the cap without producing an answer. The zeros
reflect truncation and difficulty together and carry no signal about the
internal-external trade-off.

## 5. Analysis

**H1 is largely disconfirmed in the form I stated it, for a reason I did not
anticipate.** I predicted ablation would hurt direct answering more than chain
of thought. It cannot be tested that way here, because Qwen3-4B will not
answer without reasoning. What I can compare is short reasoning against long
reasoning, and there the difference is small: at L24-31, protection is +0.060
on GSM8K and +0.020 on MATH-500, both in the predicted direction but weak. The
band L29-34 numbers will settle whether that holds where the effect is large.

**H2 is untestable.** It needed a difficulty gradient, and AIME produced no
usable data at any token budget.

**What did replicate is the paper's central dissociation.** J-space ablation
destroys mathematical reasoning while a matched random ablation leaves it
untouched. This is the result the paper reports on a much larger model, and it
holds on a 4B open-weight model using only a logit-lens approximation of the
J-lens.

**The strongest evidence that the ablation is targeted is the layer
comparison.** At L24-31 and L29-34 the perturbation size is essentially the
same (KL 0.426 vs 0.420) and the behavioural outcome is completely different
(0.920 vs 0.410). Magnitude of disturbance does not predict damage; location
does. That is difficult to explain as generic degradation.

It also validates the calibration choice. I picked bands by top-1 agreement on
wikitext rather than by which band hurt math accuracy most, precisely to avoid
selecting for the result I wanted. Selectivity rose monotonically toward late
layers, which is independently what the paper predicts: the logit lens agrees
closely with the J-lens in late layers and diverges earlier. My approximation
gets sharper exactly where the paper says it should.

**Where I was wrong along the way.** With only the L24-31 data I concluded
Qwen3-4B was surprisingly robust and that the small per-item churn was greedy
decoding instability. Both conclusions were artifacts of a band too weak to
show the effect. The lesson is that a null result under one ablation strength
says nothing until you have shown the ablation can do anything at all.

**Remaining weaknesses.** The control is not norm-matched: J-space directions
align with the residual stream by construction, so they remove more of it, and
part of the KL gap follows from magnitude rather than selectivity. The layer
comparison above partly answers this, since matched KL produced opposite
outcomes, but a norm-matched control would settle it. Problems are the first
N of each split rather than a random sample. Only the last 1500 characters of
each response are stored.

**What I would test next.** (1) A norm-matched control. (2) The paper's full
task battery: classification and one-step recall should survive while
multi-hop reasoning collapses — if ablation breaks everything equally on a 4B
model, the reasoning-specific interpretation weakens. (3) Whether chain of
thought is re-read or merely shielded: the exclusion rule protects a token
only at the position it is emitted, so a value the model still held internally
would be ablated later. Editing an intermediate result in the context and
seeing whether the final answer follows the edit would decide it.
