# Experiment design

## The grid

Three things vary:

- Prompting: direct answer, or chain of thought
- Ablation: none (clean), J-space top-k, random-direction control
- Dataset: GSM8K, MATH-500, AIME 2024

That is 2 x 3 x 3 = 18 cells. The clean rows are part of the experiment, not a
sanity check, because an accuracy drop only means anything relative to what
this model scores undamaged on that dataset.

## Thinking mode

Qwen3-4B has a hybrid thinking mode and the default is thinking ON. I checked
what the chat template actually produces (logs/01_thinking_mode.txt):

- default and enable_thinking=True render identically, with generation
  starting straight after the assistant tag, so the model is free to open its
  own <think> block
- enable_thinking=False pre-fills an empty closed block, <think>\n\n</think>,
  so the model starts generating after it and cannot use that channel

This matters more than it looks. If I had left the default, the model would
have been reasoning internally inside a think block in my "direct answer"
condition, so the direct condition would not have been direct and the whole
comparison would have been meaningless.

So thinking is disabled for every run and the difference between the two
prompting conditions comes only from the prompt text.

## Choosing the layer band

The paper ablates layers 54-79 out of 88+ on Sonnet 4.5. Qwen3-4B has 36
layers so those numbers do not transfer, and I do not want to just pick a
fraction of depth and hope.

The obvious thing would be to try several bands and keep whichever one damages
maths accuracy the most. I am deliberately not doing that, because picking the
band by looking at the outcome I am hoping to find would more or less
guarantee I find it.

Instead I calibrate on something unrelated to the hypothesis. The paper
characterises ablation strength by "pretraining top-1 match": the fraction of
positions on ordinary text where the ablated model's most likely next token
still agrees with the clean model's. Their three strengths came out at 87%
(light), 75% (medium) and 65% (heavy).

So I sweep candidate bands on a sample of generic text, measure top-1
agreement, and pick the three bands that land closest to 87 / 75 / 65. No
maths problems are involved in choosing the bands. Then I run all three
strengths in the main experiment and report all three.

Two reasons this is better: the choice cannot be accused of being fitted to
the result, and matching the paper's agreement levels makes my numbers roughly
comparable to theirs even though the model is much smaller.

## The ablation itself

At every generated token position, at every layer in the band:

1. Read the residual stream.
2. Score every vocabulary direction against it.
3. Take the top k = 10, skipping any token that is in the top 10 of the clean
   forward pass at that same position.
4. Subtract the projection onto those 10 directions.
5. Carry on with the forward pass.

k = 10 and the exclusion rule both follow the paper.

**Where it applies.** Only to tokens the model generates, not to the prompt.
The paper says "at each token position"; I am reading that as the model's own
production rather than its reading of the question, which isolates the effect
on reasoning rather than comprehension. It also halves the work. Either
reading is defensible so I am stating which one I took.

**Cost of the exclusion rule.** Knowing which tokens to skip needs the clean
model's top 10 at that position, and once ablation starts the clean and
ablated sequences diverge, so it cannot be precomputed. That means a clean
forward pass and an ablated forward pass at every generation step, roughly
doubling compute. Worth it, since dropping the rule would mean ablating the
answer the model was about to give and measuring censorship rather than
reasoning.

**Logit lens approximation.** The real J-lens needs Jacobians averaged over
about a thousand prompts, which is well outside the time budget here. The
paper says the logit lens captures much of the same workspace structure with
somewhat lower reliability, and that the logit lens is just the J-lens with J
set to the identity. So I use the model's own unembedding applied to the
normalised residual stream. This is the biggest compromise in the project and
it goes in the limitations section of the report.

## Control

The control removes k = 10 randomly chosen vocabulary directions instead of
the top 10, at the same layers, on the same problems, with the same seed.

Deliberately not Gaussian noise: using real vocabulary directions means the
only thing differing between the two conditions is whether the directions are
the active ones. If random directions do as much damage as the top-k ones,
then I have not isolated anything about the workspace and I say so.

## Prompts

Both conditions end with the same answer-format instruction so one parser
works for everything.

- Direct: "Give only the final answer. Do not show any working."
- CoT: "Think step by step, then give the final answer."

Greedy decoding throughout so runs are reproducible. I verified during setup
that the forward pass is bit-exact reproducible on this machine.

## Samples

- GSM8K: 100 problems from the test split
- MATH-500: 100 problems
- AIME: all 30 problems from the 2024 set (exact HF dataset id and revision
  recorded in the README)

Same problems in every condition, fixed seed, so comparisons are paired. Cap
of 512 new tokens for CoT and 32 for direct.

30 problems is a small sample and AIME error bars will be wide. I will report
confidence intervals and will not claim a difficulty trend on the strength of
AIME alone.

## Scoring

One deterministic parser, shared across all conditions:

- GSM8K: last number in the response, against the number after #### in the
  gold answer
- MATH-500: contents of \boxed{}, string-normalised
- AIME: integer 0-999, exact match

I report parse failure rate per cell separately from accuracy. If ablation
makes the model produce unparseable output that is a different failure from
getting the maths wrong, and averaging them together would hide it.

## Metrics

Main one: accuracy per cell.

Protection = (clean_direct - ablated_direct) - (clean_cot - ablated_cot), per
dataset. H2 says this shrinks as difficulty rises.

Also recording:

- KL divergence between clean and ablated next-token distributions, averaged
  over positions, as a measure of how much the ablation actually perturbed the
  model independent of whether the answer came out right
- mean response length, to check the ablation is not just cutting outputs short
- parse failure rate
- which directions got ablated at each position, so I can check whether values
  the model has already written stay active in the workspace afterwards

## Checks before I trust any of it

1. Clean accuracy is in a plausible range for a 4B model on each dataset. If
   clean GSM8K comes out near zero the problem is my prompting or parsing, not
   the model.
2. The ablation measurably changes the output. Already verified in setup: the
   hook writes back and the logits move.
3. The random control does less damage than the J-space ablation somewhere. If
   it does not, there is no selective effect to measure on this model.
4. Clean accuracy is off the floor before I read anything into a protection
   number.

## Order of work

1. Calibration sweep on generic text, fix the three bands
2. Clean runs
3. J-space ablation runs
4. Random control runs
5. Analysis and writing

If time runs short I drop to two ablation strengths first, then cut sample
sizes, then drop MATH-500. The control does not get cut under any
circumstances, since without it none of the numbers mean anything.
