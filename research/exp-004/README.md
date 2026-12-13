# EXP-004 · Can ticket membership guide Adam updates?

## Protocol fixed before training

Use the [EXP-003](../exp-003/README.md) MNIST split, batches, seeds 201–208,
LeNet-300-100 and scheduled Adam (0.0024 halved after 512 updates).
Measure the second consecutive validation check reaching 96%, every 64
steps through 1,536. Include 128 dense discovery steps in every budget.
Continue without rewind or moment reset. Compare validation at 256, steps
and warm time to target, misses and final test accuracy.

At step 128 keep the largest absolute 20% of each weight and bias tensor
(60% in the classifier). Compare continued dense training, immediate pruning
with zeros enforced thereafter, and four dense-forward policies. Freeze
nonmembers and apply Adam proposals to members either directly (raw) or
rescaled to the full proposal's L2 norm separately for each weight and bias
tensor (ticket). Apply the same normalization to a uniform random mask of
equal counts (random) and to the ticket with twice the relative weight on
coordinates whose nonzero gradients agree in sign on batches 129 and 130
(agreement). Probe once at step 128 and reuse both batches for training.
A zero selected norm gives a zero update.

Compare ticket with random for membership, agreement with ticket for the
probe, and raw with ticket for scaling. Look for fewer steps and lower
elapsed time than dense without extra misses or lower mean final accuracy.
