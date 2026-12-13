# Experiment tracker

The research goal is to use winning tickets to reduce the cost of learning.
Start a session by naming an ID, for example `Start EXP-001` or `Resume EXP-002`.
Priority follows the table order. Keep IDs stable when priorities change.

The [MNIST pilot results](research/mnist-early-tickets/README.md) give the
starting evidence for these open questions, including matched predictions and
the dense learning-rate schedule to beat.

| Priority | ID | Experiment | Status | Handoff or results |
| ---: | --- | --- | --- | --- |
| 1 | [EXP-001](#exp-001) | Visualize ticket structure | Done | [Inspector and LeNet results](research/exp-001/README.md) · 74 disconnected input pixels versus zero after shuffling. |
| 2 | [EXP-002](#exp-002) | Learn to generate winning tickets across initializations | Done | [MNIST results](research/exp-002/README.md) · Generated masks trailed dense on all eight seeds. No time savings. |
| 3 | [EXP-003](#exp-003) | Generate neurons on demand | Done | [MNIST results](research/exp-003/README.md) · Agreement beat random on early accuracy in 4/8 pairs and took longer at the median. Stop after one event. |
| 4 | [EXP-004](#exp-004) | Turn winning tickets into an optimizer | Done | [MNIST results](research/exp-004/README.md) · Matched tickets beat random in 8/8 pairs but took 286 ms versus 242 ms for dense. Agreement left crossing steps unchanged. |
| 5 | [EXP-005](#exp-005) | Select subnetworks by their ability to learn | Done | [MNIST results](research/exp-005/README.md) · Positive rank correlation on 6/16 seeds. Top picks trailed random on mean loss reduction. |

## Session handoff

Change the selected row to **In progress** when starting. If interrupted, leave
the latest result and next action, or mark **Blocked** and record what is missing.
Mark **Done** when the question has been tested and the evidence is linked.
A negative result counts. Keep results in Git so another checkout can read them.

For speed comparisons, choose the validation target and budget before running.
Pair initializations and minibatches where applicable. Report steps, elapsed time,
missed targets and final accuracy against a tuned dense baseline. Count discovery,
selection, extra model passes and any recompilation. Distinguish a mask's head
start at rewind from how quickly it improves during retraining.

For experiments with masks, follow the [capture guidance](AGENTS.md#capture-masks-routinely-and-inspect-them-selectively)
at run setup. Saved masks let you [compare connectivity](research/exp-001/README.md)
against another run or a matched shuffle without retraining.

## EXP-001

**Visualize ticket structure.** Build a reusable exploratory tool that can inspect
masks from different experiments. Start with a layer-by-layer view of surviving
connections, per-neuron fan-in and fan-out, and initial weight signs. Compare
two masks at the same scale, including a shuffle that preserves layer counts.

The [version 2 evaluator](scripts/evaluate.py) saves individual connections
separately from the summary when capture is enabled. Record layer paths,
seed, step or round, and rewind point. Use a small hand-checked example to verify
connectivity and reconcile totals with [the mask utilities](src/lth_jax/pruning/masks.py).
Deliver a documented way to inspect another run without modifying training code
for each experiment. Keep bias counts distinct from edges.

## EXP-002

**Learn to generate winning tickets across initializations.** Train a small
auxiliary network to choose connections or channels for a primary network from
initial weights and a few batches of activity and gradient statistics. Train
on some initialization seeds and evaluate on entirely unseen ones. Keep later
checkpoints out of the inputs at deployment.

Compare against magnitude pruning, random masks at matched density, direct mask
reuse and dense training. Measure how many new runs would repay the auxiliary
network's training cost, including its per-run inference cost. Verify candidate
tickets against fresh weights under the same mask.

## EXP-003

**Generate neurons on demand.** Start narrow. Sample candidate hidden units
and rank them by how consistently their outgoing gradients agree across two
independent minibatches. Insert a few with zero outgoing weights and check that
the model's predictions are unchanged at insertion.

Compare with random growth, ranking by gradient magnitude and training the final
width from scratch. Count candidate evaluation and changes in compiled shapes.
Use the first growth event to decide whether repeated growth is worth testing.

## EXP-004

**Turn winning tickets into an optimizer.** Keep the dense forward pass and
use ticket membership to scale or gate updates. Start with a fixed early mask,
then test whether cross-batch gradient agreement improves the rule.

Compare with ordinary pruning, randomly gated updates and scheduled dense Adam.
Match the per-layer update norm to check whether the identity of the selected
weights matters beyond changing the effective step size.

## EXP-005

**Select subnetworks by their ability to learn.** Give candidate subnetworks
the same starting logits. Update on batch A and measure loss reduction on a
disjoint training batch B, then exchange A and B. Rank by improvement per unit
time. At fixed width and discovery step, test whether the score predicts the
next 128 ordinary updates on held-out seeds.

Compare with initial loss, magnitude, mask stability and random selection.
If predictive, physically shrink the network and compare total time to target
against both dense training and the same compact architecture trained from scratch.
