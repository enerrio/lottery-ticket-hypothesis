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

## Result

**Ticket membership helped compared with random gates, but scheduled dense
Adam was faster.** Norm-matched tickets reached 96% in fewer steps and less
time than random gates and raw tickets on all eight seeds. They also beat
both on final test accuracy in every pair. Against dense, tickets led on
validation at step 256 in six pairs, reached the target earlier in steps
only once (five ties), and took longer in seven pairs. Final test wins
split 4–4.

| Policy | Validation at 256 | Steps to 96% | Time to 96% | Selection | Final test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 93.62% | 640 | 242 ms | — | 97.27% |
| Prune | 93.57% | 896 | 348 ms | 2.46 ms | 96.73% |
| Raw ticket | 93.72% | 960 | 372 ms | 2.39 ms | 96.64% |
| Matched random | 93.81% | 864 | 387 ms | 2.97 ms | 96.85% |
| Matched ticket | 94.03% | 640 | 286 ms | 2.36 ms | 97.20% |
| Matched agreement | 94.03% | 640 | 287 ms | 2.77 ms | 97.23% |

All 48 runs reached the target. Accuracies are means, steps and times are
medians. Agreement left every ticket crossing step unchanged and added just
0.03 percentage points to mean final test accuracy. Eight pairs, 64-step
checks and one timing per run limit resolution. This single probe gives
little evidence for a speed benefit. The normalization matches each model's
own dense Adam proposal, so absolute norms can diverge across trajectories.

## Checks and reproduction

All six starts matched on validation accuracy at step 128 within seed.
The four magnitude policies shared identical membership, including the
support of the agreement scales. Every mask selected 53,640 weights and
86 biases. Using Layer.measures(), mean fan-in/out by layer was 156.8/60,
60/20 and 60/6 for both mask types. Ticket masks left an average 113.5
input pixels with no trainable outgoing edge versus zero for random.
Across both hidden layers, 0.5 units on average lacked trainable incoming
edges and 0.25 lacked trainable outgoing edges, versus zero for random.
Initial positive weight shares were 50.9%, 58.0%, 44.3% for tickets and
49.9%, 50.2%, 49.5% for random. Frozen edges still contribute to gated
forward passes.

Run `.venv/bin/python scripts/selective_updates.py` after locked setup.
[Metadata](metadata.json) records settings, revision, packages and first-use
costs. [Measurements](results.csv) use seconds and fractions. Seed offsets
1000, 2000 and 3000 control batch order, policy order and random membership.
Local snapshots use rewind 128 to identify the continuation point.

Warm times include optimizer setup, validation, discovery, selection and
both extra gradient passes for agreement. They exclude input preparation,
model initialization, snapshot writes and final testing. All policies use
dense arrays and fixed shapes. A separate 256-step CPU warm-up per policy
took 1.48 s total including JIT compilation and testing, with compiled work
shared across policies. The matched methods still compute full gradients
and Adam moments and reduce each tensor every step. Selection alone accounts
for only a few milliseconds of their time to target.
