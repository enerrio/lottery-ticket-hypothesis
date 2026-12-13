# Early tickets and training speed on MNIST

These exploratory runs preceded the [experiment backlog](../../EXPERIMENTS.md).
They suggest two controls for future work. Match starting predictions when
studying trainability, and compare speed against a dense learning-rate schedule.

All studies used LeNet-300-100, Adam, batches of 64 and the same 5,000 validation
examples held out from the MNIST training set. The split used the first 5,000
indices of `numpy.random.default_rng(20261212).permutation(60000)`. Magnitude
pruning at 80% with half the rate in the classifier kept 53,726 of 266,610
parameters. These short validation runs do not establish a winning ticket at
full training budget or measure test accuracy.

## Did the original signs help after matching predictions?

[learning.csv](learning.csv) records validation accuracy and cross-entropy
after `t` dense discovery updates and `u` additional updates on disjoint batches.
Seeds 41–48 formed four pairs with the same batch order within each pair.
Each initialization served once as the source of a mask and once as its
partner (`other`). Rewinds started with fresh optimizer state.

In `probe`, the step-128 mask applied to the original initialization (`own`)
averaged **83.80%** accuracy before retraining, versus **10.12%** with the
partner's initialization (`cross`). Replacing just the signs, including bias
signs, gave **9.45%** (`sign_swap`). The `reverse` control selected by the
magnitude of twice the initial weights minus the learned weights. The `dense`
and `continue_masked` controls continued from step t with optimizer state intact.

In `swap`, the two letters identify the trainable start A and the fixed logit
donor B. T uses the original signs and S uses the partner's signs under the
same mask and initial magnitudes. Predictions during training were
`f(x, θ) − f(x, A) + f(x, B)`, starting at θ = A. Only θ received gradients.
This diagnostic requires extra forward passes.

| Step-128 mask, mean validation accuracy | At rewind | 32 updates | 256 updates |
| --- | ---: | ---: | ---: |
| Original signs, control logits (TS) | 9.45% | 86.82% | 92.25% |
| Swapped signs, control logits (SS) | 9.45% | 65.00% | 91.01% |

The early advantage persisted with identical starting logits and shrank
substantially as retraining continued. This leaves open which features of
the sign pattern matter and whether they transfer to other tasks.

## Which method reached 96% fastest?

[targets.csv](targets.csv) records the second of two consecutive validation
checks at or above each target, checked every 64 updates through step 1,536.
Misses have `reached=False` and blank crossing fields. The final metrics repeat
across thresholds for a given run. Accuracies and thresholds are fractions.

The final comparison (`factorial`, seeds 73–84) started dense at 0.0024.
After 512 updates, pruning (`fixed`) zeroed the unselected weights, while
freezing (`freeze`) preserved their forward contribution and masked their Adam
updates. The `decay` variants halved the learning rate. All kept optimizer state.

| Treatment | Median updates to 96% | Median warm CPU time |
| --- | ---: | ---: |
| dense | 864 | 319 ms |
| decay | 640 | 241 ms |
| fixed | 704 | 290 ms |
| fixed_decay | 704 | 288 ms |
| freeze | 640 | 266 ms |
| freeze_decay | 640 | 267 ms |

All arms reached 96% on all 12 seeds. Scheduled dense training beat constant-rate
freezing on elapsed time in 11 of 12 pairs. At the exploratory 96.5% threshold
the split was 6–6. Masking still used dense operations. Timings include the
prefix, selection, training and synchronized validation. They exclude loading,
batch preparation, model construction and initial compilation. Each method
ran once per seed in randomized order after a separate warm-up.

## Earlier controls and provenance

- `standard` and `higher` screened interventions on seeds 51–58 at 0.0012 and
  0.0024. The primary target was 95%. The `dense_2lr` control repeats the
  higher-rate dense trajectory. Numeric suffixes give the intervention step.
- `subtract` removed the initialization component on unselected coordinates
  once. `random` used the same intervention with shuffled selections per tensor.
  `extrapolate` extended the learned displacement by the same norm per tensor.
  `zero_once` allowed the zeroed weights to train again.
- After exploring thresholds, the `timed` follow-up on seeds 61–72 and
  `factorial` used 96% as the primary target. In `timed`, the arm named
  `higher` used 0.0036. Only these two studies recorded elapsed seconds.
- [Run metadata](metadata.json) includes the base Git revision, environment,
  input hashes, study settings and SHA-256 hashes of the local pilot scripts.
  The scripts, raw histories and full report remain local under
  `runs/ticket-pilot-B4TC7JC7/`. The committed tables support reanalysis.
  They contain no individual mask edges for EXP-001.
