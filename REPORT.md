# J-space ablation and chain of thought on Qwen3-4B

Om Nitin Patil - CS 2881R Homework Zero
Repository: https://github.com/ompatil-tech/cs2881-hw0
Full process narrative, calibration data and errors: `APPENDIX.md`

## 1. Hypothesis

Pre-registered in `HYPOTHESIS.md`, committed before any experiment ran.

**H1.** Ablating the J-space should hurt direct answering more than chain of
thought, replicating the paper on Qwen3-4B.

**H2.** That protection should shrink as problems get harder (GSM8K >
MATH-500 > AIME), because writing steps down only substitutes for internal
memory to the extent the needed state reaches the page; on hard problems more
of it (strategy, discarded approaches) never does.

Protection = (accuracy drop, direct) - (accuracy drop, CoT). I pre-registered
four disconfirming outcomes and three confounds, including that chain of
thought generates more tokens and therefore absorbs more ablation events.

## 2. Experiment design

Dataset (GSM8K, MATH-500, AIME) x prompting (direct, CoT) x ablation (clean,
J-space, random control), at two layer bands, with reruns at larger token
budgets: roughly 4,000 generations, each ablated one costing two forward
passes.

**Ablation.** At each generated position, across a layer band, score every
vocabulary direction against the residual stream, take the top k=10 excluding
any token in the clean model's top-10 predictions at that position, and
project those directions out. Generated positions only, not the prompt. The
exclusion rule requires a clean forward pass alongside the ablated one at
every step.

**Control.** Ten random vocabulary directions, same layers, same k, same seed.
Not norm-matched: J-space directions are selected for alignment with the
residual stream and so remove more of it. See section 5.

**Band choice.** I pre-registered a rule (sweep bands on wikitext, no math
data, match the paper's 0.87/0.75/0.65 top-1 agreement targets). The rule
failed: no band reached 0.87, and the bands it did select sat mid-network
where the paper says the logit lens is a poor J-lens proxy. I switched
criterion post-hoc to selectivity against the random control, still measured
on wikitext with no math data. Full narrative and the superseded `picks`
blocks are in `APPENDIX.md` and the committed calibration files.

**Thinking mode.** Qwen3-4B defaults to thinking ON, which would make the
"direct" condition not direct. Disabled for all runs (`enable_thinking=False`,
verified in `logs/01_thinking_mode.txt`); the difference between conditions
comes only from the prompt.

**Approximation.** The J-lens needs Jacobians averaged over ~1000 prompts,
outside the time budget. I use the logit lens, which the paper describes as
capturing much of the same structure with lower reliability.

## 3. Experimental details

Qwen3-4B, greedy decoding, bf16, one GPU per job on Brown's Oscar cluster.
Bands L24-31 and L29-34, k=10. `openai/gsm8k[main/test]` (first 100),
`HuggingFaceH4/MATH-500[test]` (first 100), `HuggingFaceH4/aime_2024[train]`
(all 30, AIME I+II 2024). Calibration text
`Salesforce/wikitext[wikitext-103-raw-v1/test]`. Token caps 512, with 2048
reruns. Settings, prompts and reproduction commands in `README.md`.

Before spending compute I verified the hooks: the projection is removed
(residual 1.9e-05, bf16 rounding) and the modified tensor is consumed by later
layers (logits move by 3.2). If a hook's return value is quietly ignored you get an experiment that looks fine and measures nothing.

## 4. Experimental results

![main effect](figures/fig1_main_effect.png)

**Main result, chain of thought, band L29-34** (n=100, Wilson 95% CI):

| dataset | clean | J-space | random |
|---|---|---|---|
| GSM8K | 0.920 [.850,.959] | **0.410** [.319,.508] | 0.940 [.875,.972] |
| MATH-500 | 0.550 [.452,.644] | **0.100** [.055,.174] | 0.550 [.452,.644] |

All control cells sit inside the clean interval. At band L24-31 the same
procedure leaves GSM8K CoT at 0.920, unchanged.

**The ablated model degenerates into repetition.** Detecting responses whose
tail is dominated by a repeated 1-3 word n-gram (`scripts/13_degeneracy.py`):

| cell (CoT) | truncated | degenerate |
|---|---|---|
| GSM8K J-space L29-34 | 55 | **46** |
| MATH-500 J-space L29-34 | 90 | **65** |
| MATH-500 clean L29-34 | 43 | **0** |
| MATH-500 random L29-34 | 40 | **0** |
| GSM8K J-space k=50, L24-31 | 4 | **0** |

Truncation on its own does not explain this: the clean and random cells truncate at 43%
and 40% with zero degenerate responses, and the k=50 cell at L24-31 is a larger perturbation by KL (0.539 vs 0.420) with
zero - though smaller by the J-space-specific measure (see section 5), so this
is not clean evidence that lateness itself causes the loops; what causes them
is unresolved. The paper reports the same qualitative pattern independently -
larger k and later layer ranges tend to impair coherence - which lumps k in with
lateness rather than isolating either. Among responses that do finish, accuracy stays near
clean (0.848 vs 0.929 on GSM8K), so what breaks is coherent continuation rather
than arithmetic.

| cell (L29-34) | accuracy | produced an answer | accuracy given an answer |
|---|---|---|---|
| MATH-500 CoT clean | 0.550 | 58% | 0.897 (52/58) |
| MATH-500 CoT J-space | 0.100 | 10% | 0.900 (9/10) |
| GSM8K CoT clean | 0.920 | 99% | 0.929 (92/99) |
| GSM8K CoT J-space | 0.410 | 46% | 0.848 (39/46) |

Ablated runs lengthen (267->374 tokens on GSM8K, 398->487 on MATH-500) and
truncate (1%->55%). These conditional accuracies come from just 10 and 46 responses and their intervals overlap the clean ones, so I would not lean on them.

**A larger budget does not rescue it.** At 2048 tokens the ablated model
burns 1316 and 1829 tokens and still scores 0.400 and 0.130, while the clean
model recovers (MATH-500 0.550 to 0.760, truncation 43% to 6%). Budget-matched,
MATH-500 is 0.760 clean against 0.130 ablated.

**H1: chain of thought was more vulnerable, not less** (band L29-34, 512):

| dataset | drop, direct | drop, CoT | protection |
|---|---|---|---|
| GSM8K | 0.190 | 0.510 | **-0.320** |
| MATH-500 | 0.260 | 0.450 | **-0.190** |

CoT generates ~2x the tokens and so absorbs ~2x the ablation events.
Normalising by generated tokens moves the ratio from 2.68x to 1.23x on GSM8K
and 1.73x to 1.19x on MATH-500. That shrinks the gap but does not close it, and the thing I am dividing by is itself changed by the ablation.

**The direct condition is not direct, and AIME is unusable.** Told to give
only the final answer, Qwen3-4B reasons anyway - 120 tokens against 267 for the
CoT prompt, and the same clean accuracy - so what I varied was how much
reasoning it wrote, not whether it reasoned. My first run capped direct
responses at 48 tokens and 98% hit that cap mid-sentence, which is where the 7%
I first recorded came from; I caught it by recomputing truncation rates rather
than trusting the accuracy table. AIME ran only at L24-31, and even at 2048
tokens clean accuracy is 2/30 with most responses truncated, so it supports
nothing. Both are detailed in APPENDIX.md.

## 5. Analysis of results

**What holds.** J-space ablation collapses chain-of-thought math accuracy
while a random-direction ablation at the same layers with the same k does not,
and what breaks is coherent continuation, not arithmetic.

**What does not hold at full strength.** Two things, and I would rather name
them than let a reader find them.

*Selectivity is only partly established.* The control is not norm-matched, so
it shows that removing ten near-orthogonal directions is harmless, not that
removing ten directions of comparable magnitude is. Worse, I chose the band by
maximising the J-space-versus-random contrast, and then report that contrast
as a finding. The math outcome was not selected for - no math data entered the
band choice - but the control's null partly was.

*Location matters more than magnitude.* Comparing the two bands at k=10 is
confounded - similar mean KL but different calibrated strength, different
widths, and KL itself deflates once a run locks into repetition. So I matched
strength at fixed location instead, sweeping k at L24-31 until wikitext
agreement matched L29-34's:

| condition | agreement | mean KL | GSM8K CoT accuracy |
|---|---|---|---|
| clean | 1.000 | - | 0.920 [.850,.959] |
| L24-31, k=10 | 0.635 | 0.426 | 0.920 [.850,.959] |
| **L24-31, k=50** | **0.523** | **0.539** | **0.820** [.733,.883] |
| L29-34, k=10 | 0.515 | 0.420 | 0.410 [.319,.508] |

The two are matched on agreement to within measurement error (SE ~0.006 over
6,144 positions) and the earlier band is the larger perturbation by KL, yet it
does far less damage. So the size of the perturbation is not what predicts the
damage; where you apply it is. Two caveats. The bands differ in width (8 layers
vs 6), so location is not cleanly isolated. And matched total agreement is not
matched selectivity: at L24-31 k=50 a random ablation of the same size already
costs 0.375 of the 0.477 agreement lost, against 0.151 of 0.485 at L29-34, so the late band is the more targeted perturbation of the two. Subtracting,
the J-space-specific component is 0.102 of agreement lost at L24-31 k=50 against
0.334 at L29-34 - 3.3x larger, for a 5.1x larger accuracy drop (0.510 against
0.100). The scaling is super-linear, so specific magnitude does not cleanly
account for the gap either. Neither a pure location account nor a pure
specific-magnitude account survives this comparison: my design matched total
agreement, not specific agreement, and the confound I set out to remove has
moved rather than gone.

*The failure is degenerate repetition, which cuts against the workspace
reading.* At 0.515 agreement the ablated model disagrees with the clean one on
nearly half of next-token predictions on ordinary text, and on 46/100 GSM8K and
65/100 MATH-500 items the output collapses into a loop. That looks like broad
degradation rather than a specific reasoning deficit, which is what I flagged in
HYPOTHESIS.md after the paper's note that on their smallest model ablation
degrades coherence first. Two things complicate that reading: the same-size
random control produces zero degeneracy, and so does a larger perturbation at
L24-31. But there is a mechanical account I cannot rule out. Inside a loop the
clean reference predicts the loop's continuation, so those tokens are shielded
by the exclusion rule while the ablation strips the strongest directions the
model has not yet said - the escape routes. My pre-registered per-position
logging, which I never implemented, is the test.

*"The core dissociation replicates" is not yet earned.* The capability battery
that would separate a selective workspace effect from broad degradation -
classification and one-step recall surviving while multi-hop reasoning collapses
- is the next experiment, not a finished one.

**An alternative explanation for H1 I cannot rule out.** I ablate generated
positions only, where the paper ablates at every token position. Sparing the
prompt spares comprehension-phase computation, which is proportionally more of
the direct condition's work, so the deviation biases against exactly the
asymmetry H1 predicted.

**H1 is disconfirmed; H2's premise failed with it.** Protection is negative on
both datasets. I pre-registered the exposure confound as a reason a
*confirmation* would be conservative; using it as a post-hoc correction is a
weaker move and the corrected figures carry no uncertainty. H2 assumed
positive protection to shrink; the surviving two-point gradient is
flat-to-opposite, and AIME contributed nothing.

**Where I was wrong.** With only L24-31 I concluded the model was robust and
that per-item churn was greedy-decoding noise. Both were artifacts of a band
too weak to show any effect. A null at one ablation strength tells you nothing until you have shown the ablation can do anything at all.

**Other limitations.** Generation is not reproducible across GPU types - the
clean runs at the two bands are the same computation and returned 0.53 and 0.55
on MATH-500 CoT, a noise floor of ~2 points my intervals do not capture. The
parser falls back to the last number in the text, which hands truncated
responses a free guess and pushes measured damage down. Problems are the first
N of each split. Two pre-registered items went unattempted: a strategy-first
prompt (H3) and per-position logging of ablated directions. More in APPENDIX.md.

**What I would test next.** A norm-matched control. The paper's task battery,
where classification and one-step recall should survive while multi-hop
reasoning collapses. And editing an intermediate result in the context
mid-generation to see whether the final answer follows the edit, which would
distinguish chain of thought being re-read from being merely shielded by the
exclusion rule.
