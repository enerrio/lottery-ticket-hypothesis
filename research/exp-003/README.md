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

## Result

**Stop after one event.** At step 256, agreement beat random growth in four
pairs, tied in one and lost in three. Their means differed by just one correct
prediction across eight 5,000-example evaluations, in random's favor.
Agreement never beat staying narrow at this checkpoint (two ties). Its median
time to target exceeded random by 4 ms and dense by 15 ms. Neither criterion
for repeating growth was met.

| Policy | Validation at 256 | Steps to 96% | Time to 96% | Growth event | Final test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 93.62% | 640 | 233 ms | — | 97.27% |
| Stay narrow | 93.47% | 640 | 232 ms | — | 97.28% |
| Random | 93.42% | 640 | 244 ms | 0.38 ms | 97.24% |
| Magnitude | 93.38% | 640 | 243 ms | 0.55 ms | 97.31% |
| Agreement | 93.41% | 640 | 248 ms | 0.55 ms | 97.29% |

All 40 runs reached the target. Accuracies are means, steps and times are
medians. All 24 insertions preserved logits exactly. Each selected 20 distinct
units. The four narrow starts matched on validation accuracy at step 128
within every seed. Agreement split final test wins 4–4 with dense. Eight
seeds and one timing per run give limited precision for small differences.

### Costs and reproduction

Run `.venv/bin/python scripts/grow_neurons.py` after locked setup.
[Metadata](metadata.json) records the revision, environment and settings.
[Measurements](results.csv) use fractions and seconds and include the selected
candidate indices. The candidate key uses seed + 3000. The narrow model
inherits the first 80 rows and corresponding output columns of the full
initialization, including its output weight scale.

Growth time includes sampling, selection, insertion and Adam state expansion.
Both ranking methods evaluate 200 candidates on two batches, using the
activation times softmax residual to compute each outgoing gradient. Random
skips both probes. Training time includes synchronized validation and growth
checks and excludes data preparation, model initialization and final testing.

Growth changes training shape once, requiring two compiled widths versus one
for either fixed model. A separate 256-step CPU warm-up per policy took
1.99 s total including compilation, validation and testing. In order, dense
took 487 ms, narrow 326 ms, random 413 ms, magnitude 380 ms and agreement
382 ms. Growth runs reused both compiled widths. These first-use costs include
shared work and cannot isolate compilation alone. The table uses warmed runs
in randomized order within seed.
