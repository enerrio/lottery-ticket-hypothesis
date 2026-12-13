# EXP-005 · Can one update predict the next 128?

## Protocol fixed before measurement

Use the prior MNIST split and scheduled Adam. At step zero draw 16 uniform
subsets of 50 of the 100 second-layer units per fresh seed (301–316).
Keep the common output bias and zero the readout weights so every input has
identical logits across candidates. Slice out the compact model directly.
Initial loss therefore ties. Random selection has the same expected result,
the within-seed mean over all candidates.

Take one Adam step on A and measure cross-entropy reduction on B, then
reverse from the untouched start. Divide the mean gain by median synchronized
time for both directions over five warmed trials. Compare raw gain, mean
absolute incoming weight and stability (Jaccard overlap of top-half absolute
readout weight masks after the two independent steps). Break ties by draw
order. Use disjoint training batches of 64 for A, B and the following 128
ordinary updates. Discard probe updates and moments.

Primary outcome is validation loss reduction on 5,000 examples. Report
within-seed Spearman correlations and selected outcomes. Advance to a timed
96% target comparison only if the time-normalized score has positive
correlation in at least 12 of 16 seeds and its top pick beats expected random
on mean loss reduction. This is an exploratory screen.

## Result

**Stop after the prediction screen.** The time-normalized score ranked
candidates in the right direction on 6 of 16 seeds. Its top pick reduced
validation loss by 0.00147 less than expected random selection on average.
Removing the timing denominator gave a similar mean rank correlation.
Neither criterion passed, so we did not benchmark time to 96% against dense
or compact training from scratch.

| Selection | Mean Spearman ρ | Positive seeds | Loss reduction | Validation accuracy | Picks above random by loss reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain per second | −0.064 | 6/16 | 1.90961 | 88.26% | 5/16 |
| Raw gain | −0.061 | 8/16 | 1.90862 | 88.23% | 6/16 |
| Magnitude | −0.039 | 8/16 | 1.90921 | 88.26% | 7/16 |
| Mask stability | −0.095 | 4/16 | 1.91050 | 88.32% | 7/16 |
| Initial loss (first draw) | undefined | — | 1.90889 | 88.23% | 7/16 |
| Uniform random (expectation) | — | — | 1.91108 | 88.29% | — |

Loss reduction and accuracy are seed means at update 128. The initial-loss
row shows the realized tie break. The random row averages every draw.
The experiment tests one width, discovery step and initialization scheme.
With a zero readout, the first gradient only updates the output layer.
The probe therefore misses how hidden features adapt in subsequent steps.
These small differences provide little evidence for choosing a subnetwork
by any of the tested scores.

## Reproduction and checks

Run `.venv/bin/python scripts/score_subnetworks.py` after locked setup.
[Metadata](metadata.json) records the revision, CPU environment and settings.
The training permutation uses seed + 1000 and subset draws use seed + 3000.
Run `.venv/bin/python research/exp-005/summarize.py` to summarize the saved
[measurements](results.csv). Accuracy is a fraction and probe time is in seconds.

The median paired probe took 0.419 ms. Summing per-candidate medians gives
6.81 ms per 16 candidates at the median seed for one sweep. Each trial
includes two independent Adam steps and two cross-batch forward passes.
Timing excludes sampling, slicing, stability ranking, validation and mask I/O.
The study repeated each probe five times. A separate warm-up candidate on
seed 90 took 524 ms including compilation and the 128 training steps.

Initial validation losses matched within every seed. All 256 local masks
retained 235,200, 15,000 and 500 edges respectively, plus 300, 50 and 10
biases. The same 50 units connected both sides of the reduced layer.
All 500 retained output weights started at zero. The mask fraction of 0.5
refers to second-layer units removed.
