# EXP-003 · Does gradient agreement help choose new neurons?

## Protocol fixed before training

Repeat the [EXP-002](../exp-002/README.md) MNIST split, seeds 201–208, batch
order and Adam schedule (0.0024 halved after 512 updates). Train 1,536 steps
and time the second consecutive validation check at or above 96%, every 64
updates. Compare full LeNet-300-100 with its first 80 second-layer units
held at that width and three variants grown to 100 after step 128.

Sample the same 200 ReLUs per seed for each growth policy. Select 20 uniformly
without replacement, by mean outgoing gradient norm, or by cosine similarity
between outgoing gradients on the next two disjoint training batches of 64.
Reuse both batches in training. Insert zero output columns and pad Adam moments
with zeros, retaining the global step. Check all 5,000 validation predictions
and logits at insertion. Include these checks and selection in warm elapsed
times. Record first-use costs separately for both widths and all policies.

Advance to repeated growth only if agreement beats random on validation
accuracy 128 updates after insertion in a majority of pairs and improves
median time to target over random and dense without more misses.
