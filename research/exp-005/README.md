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
