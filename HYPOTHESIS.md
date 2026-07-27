# Hypothesis

Written before running any experiments.

## What the paper found

Anthropic ablate the J-space and find that GSM8K solved with chain of thought
holds up much better than the same problems answered directly. Their reading is
that the model writes on the page what it would otherwise have to hold
internally, so the page takes over from the workspace.

## What I expect

**H1.** The same pattern should show up on Qwen3-4B. Ablation should hurt
direct answering more than it hurts chain of thought.

**H2.** That advantage should get smaller as the problems get harder. Biggest
on GSM8K, smaller on MATH-500, smallest on AIME.

My reasoning: writing steps down only replaces internal memory for the parts
that actually reach the page. On an easy arithmetic problem that is close to
everything. You write 940, you write 141, you add them, and there is not much
left over. On a hard problem a lot of what you are holding never gets written:
which approach you picked, what you already tried and dropped, where you think
the argument is going. So I would expect the page to be a worse substitute the
harder the problem gets.

I will measure this as protection = (accuracy drop for direct) - (accuracy drop
for CoT). H2 says protection is largest on GSM8K and smallest on AIME.

**H3, if there is time for it.** If my reasoning behind H2 is right, then
making the model write its strategy down should bring some of the protection
back. I want to try a third prompt on MATH-500 that asks for an explicit plan
before solving. If protection does not recover, then my explanation for H2 is
probably wrong even if the H2 trend itself shows up.

## What would show I am wrong

Protection stays flat across the three datasets. That would mean chain of
thought substitutes just as well at every difficulty level and H2 is wrong.

Protection gets larger with difficulty. That is the opposite of H2, and more
interesting than being right.

The random direction control hurts accuracy as much as the real ablation. Then
I have not isolated anything specific to the workspace and cannot test either
hypothesis on this model. I would report that rather than work around it.

Ablation barely changes accuracy at all. That most likely means my logit lens
approximation is not finding the workspace, which is a problem with my method
rather than a result about the model.

## Confounds I know about going in

**Floor effects.** Qwen3-4B is small and AIME is hard. If clean accuracy on
AIME is already close to zero then there is no room for it to drop, and
"protection disappeared" would only mean there was nothing there to protect. I
will report clean accuracy for every cell before looking at anything else, and
I will not read a difficulty trend into cells that are already on the floor.

**Chain of thought absorbs more ablation.** The ablation fires at every token
position, and a chain of thought run produces far more tokens than a direct
answer, so it takes much more total interference. That works against H1. If H1
holds anyway I would trust it more than if the two conditions were matched.

**Is the chain of thought actually being re-read, or just shielded?** The
method skips ablating directions for tokens the model is about to output, so a
value is protected at the moment it gets written. That protection is only for
that one position though. At later positions the same value would be ablated if
the model were still carrying it internally. So if chain of thought stays
robust across a long chain, the model is probably reading the value back from
the context rather than holding it in the workspace, since the written token is
re-embedded at layer 0 which is below the ablation band. I want to check this
directly by logging which directions are in the top-k at each position and
seeing whether values the model has already written stay active internally
afterwards. The stronger version of this test would be to edit an intermediate
result in the context and see whether the final answer follows the edit, but
that needs a separate pipeline so it goes in the next steps section.

## How confident I am

Fairly confident on H1, since it is replicating a published result, just on a
much smaller model than they used.

Not confident on H2. The floor problem on AIME could easily make it
untestable, and I am not sure a 4B model reasons well enough for the strategy
argument to apply to it at all.

There is a real chance the honest answer here is that Qwen3-4B is too small to
show a clean selective effect. The paper already notes that on Haiku 4.5, their
smallest model, the ablation degrades coherence before producing any
interesting change. Qwen3-4B is a lot smaller than that. I would rather report
a clean negative than dress up noise.
