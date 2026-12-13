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

## Result

**No generated ticket matched dense test accuracy in eight pairs.** The scorer
beat random and initial magnitude on all eight seeds. Original weights beat
fresh weights under the identical generated mask in seven pairs, by 0.15
percentage points on average across all eight. Direct reuse split the pairs
4–4 with the scorer and achieved almost identical mean accuracy.

| Method | Start validation | Reached 96% | Updates | CPU ms | Final test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 10.47% | 8/8 | 640 | 241 | 97.27% |
| Step-128 magnitude | 75.97% | 8/8 | 928 | 412 | 96.85% |
| Generated | 16.28% | 7/8 | 1,408 | 545 | 96.25% |
| Generated, fresh weights | 10.49% | 4/8 | 1,408 | 540 | 96.10% |
| Reuse | 9.58% | 5/8 | 1,472 | 566 | 96.25% |
| Initial magnitude | 8.99% | 2/8 | 1,504 | 573 | 95.96% |
| Random | 10.31% | 0/8 | — | — | 95.77% |

Accuracies are means over all seeds. Updates and elapsed time are medians
among hits only, so methods with misses cover different seeds. Generated
masks recovered 42–44% of the parameters selected by step-128 magnitude
on each seed, compared with 31–33% for initial magnitude. The scorer learned
some transferable structure but recovered little of the teacher's head start.
This small experiment leaves full-budget performance open.

### Cost

Teacher discovery and feature extraction took 0.847 s and fitting took
0.760 s including compilation. Generating a mask averaged 5.37 ms per run
including probes and ranking, versus 45.93 ms for step-128 discovery.
Selection alone would repay 1.607 s in 40 runs against repeated discovery.
**There is no end-to-end break-even** against dense or step-128 magnitude.
On all seven shared hits the scorer was slower than both, averaging 305 ms
extra versus dense and 163 ms versus magnitude. It missed on seed 208.
Even at fixed budget the mean training plus selection times were 625 ms
generated, 580 ms dense and 644 ms magnitude, with different final accuracies.

Times include synchronized validation from initialization onward. The warm
comparison excludes shared data preparation, initialization, disk I/O, final
test scoring and a separate 0.804 s warm-up covering all arms and remaining
compilation. Reuse assumes an available donor. Fresh weights are charged the
same selection cost as their paired generated mask. All arms use dense kernels.
Each ran once in randomized order per seed, so small timing differences are
uncertain.

### Reproduction

Run `.venv/bin/python scripts/generate_tickets.py` from the repository root
after locked setup. The custom runner writes a fresh directory under
`runs/` with configuration snapshots, the scorer and inspector-compatible
masks. [Metadata](metadata.json) records the revision and environment.
[Measurements](results.csv) use fractions and seconds. Add selection time to
training time for total cost. Blank crossing fields indicate misses.
The seed column identifies the pair. Fresh initialization adds 100.

The scorer has one hidden layer of 16 ReLUs. Features are signed and absolute
fan-in-scaled weight, normalized mean gradient, mean absolute gradient, mean
gradient sign, alignment with descent, source mean, destination activation
frequency (mean probability for outputs), layer index and a bias indicator.
Four batches are probed without updating weights and reused at training start.
Adam fits binary membership for 512 updates of 2,048 sampled parameters.
Each mask retains 53,640 weights and 86 biases. Saved masks were checked for
per-layer bias counts, total size, identical fresh-weight support and exact
donor reuse.
