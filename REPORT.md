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

**Calibration.** Selectivity — how much more J-space ablation degrades top-1
agreement than the random control — rises sharply toward the end of the model:

| band | J-space agreement | random | ratio |
|---|---|---|---|
| L17-26 | 0.724 | 0.753 | 1.12x |
| L24-31 | 0.635 | 0.802 | 1.84x |
| L29-34 | 0.515 | 0.849 | **3.22x** |

**Accuracy, band L24-31.** Chain of thought, Wilson 95% CI:

| dataset | clean | J-space | random |
|---|---|---|---|
| GSM8K | 0.920 [.850,.959] | 0.920 [.850,.959] | 0.920 [.850,.959] |
| MATH-500 | 0.530 [.433,.625] | 0.550 [.452,.644] | 0.510 [.413,.606] |
| AIME | 0.000 | 0.000 | 0.000 |

**Perturbation size (mean KL, clean vs ablated next-token distributions).**

| cell | J-space | random | ratio |
|---|---|---|---|
| GSM8K CoT | 0.426 | 0.011 | 39x |
| MATH-500 CoT | 0.281 | 0.011 | 26x |
| GSM8K direct | 0.540 | 0.017 | 32x |

**Per-item churn (answers that flipped either way, out of 100).**

| cell | J-space | random |
|---|---|---|
| GSM8K CoT | 8 | 4 |
| MATH-500 CoT | 14 | 12 |

**Truncation.** GSM8K CoT: 0-4% hit the 512-token cap, ~100% produced a real
`\boxed{}` answer — clean. MATH-500 CoT: 44% truncated; among finished
responses accuracy was 0.893 / 0.927 / 0.836. All AIME responses hit the cap in
every condition. All direct-condition runs used a 48-token cap and 83-98% hit
it (see §5).

[PENDING: band L29-34 results]
[PENDING: direct condition rerun at 512 tokens]

## 5. Analysis

**The ablation is real, and it is at least partly selective.** It perturbs the
output distribution 26-39x more than the control, and the selectivity gradient
across layers matches something the paper states independently: the logit lens
(which I use as an approximation to the J-lens) agrees closely with the J-lens
in late layers and diverges earlier. My selectivity rises from 1.12x in mid
layers to 3.22x at L29-34. That the approximation's accuracy varies with depth
exactly where the paper says it should is the strongest internal evidence I
have that the implementation is doing what I think.

The caveat: my control is not norm-matched. J-space directions align with the
residual stream by construction, so they remove more of it. Some of the KL gap
follows from magnitude rather than from those directions being special. This
weakens the selectivity claim; it does not weaken the null below.

**Accuracy does not move.** GSM8K chain of thought is 92% in all three
conditions. The strongest result here is a dissociation: the random control
perturbs the distribution 25x less than J-space ablation and produces
essentially the same number of flipped answers (12 vs 14 on MATH-500). So the
flips look like the intrinsic instability of greedy decoding under any
perturbation, not damage caused by removing the workspace. Qwen3-4B rewrites
its entire reasoning trace and lands on the same answers at the same rate.

**H1 was not testable as I built it, and that is my error.** The direct
condition used a 48-token cap on the assumption the model would comply with
"give only the final answer". It does not. 98% of GSM8K direct responses hit
the cap mid-reasoning. The 7% accuracy I first recorded is what survives being
cut off, not the model's ability to answer without working — one response was
even scored correct because the fallback parser found an intermediate value in
truncated arithmetic. I found this by recomputing parse and truncation rates
from stored responses rather than trusting the first accuracy table, and it is
being rerun with a 512-token budget. The honest form of the question is now
whether the direct/CoT contrast can be constructed on this model at all, given
it appears to reason regardless of instruction.

**H2 was not testable either.** Every AIME response hit the token cap in every
condition, so AIME is truncation, not difficulty. I flagged floor effects on
AIME as a risk in the pre-registration; the actual cause turned out to be my
token budget rather than the model's ability.

**What remains unexplained.** Whether chain of thought survives because the
model re-reads the page or because writing a value shields it from ablation at
that position. The exclusion rule protects a token only at the moment it is
emitted; if the model still held the value internally it would be ablated at
later positions. So sustained robustness suggests re-reading, but I have not
shown it.

**What I would test next.** (1) A norm-matched control, equalising how much
residual norm each condition removes, which is the cleanest fix to the main
methodological gap. (2) The paper's own dissociation — classification and
one-step recall should survive ablation while multi-hop reasoning collapses. If
that holds on Qwen3-4B, the math null is a fact about robustness; if the
ablation breaks everything equally, it is generic damage and I would say so.
(3) Corrupting an intermediate result in the context mid-generation and seeing
whether the final answer follows the edit — the decisive test of re-reading.
