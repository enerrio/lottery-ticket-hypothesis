# EXP-002 · Can a learned mask transfer to new initializations?

## MNIST protocol fixed before training

Use LeNet-300-100 seeds 101–108 for supervision, 201–208 for evaluation and
301–308 for fresh weights. Fit a shared per-parameter MLP to predict membership
in the step-128 magnitude mask. Inputs come only from initial weights, activity
and gradients on four training batches at initialization. Rank separately per
tensor, pruning 80% (40% in the classifier). Compare with initial magnitude,
step-128 magnitude rewound to initialization, a random mask, direct reuse of
seed 101's mask, the generated mask on fresh weights and dense training.

Use the [pilot](../mnist-early-tickets/README.md) split, batches of 64,
Adam at 0.0024 halved after 512 updates for every arm, 1,536 updates total.
Pair minibatches within seed. Measure starting validation accuracy and time
through the second consecutive check at or above 96% (every 64 updates).
Include selection and discovery in time to target. Compare final test accuracy
with paired dense at this short budget. Estimate how many deployments recover
training cost from warm time savings, only where the target is reached.
