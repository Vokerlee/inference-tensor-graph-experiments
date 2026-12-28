# Perfect child order at a fixed vertex order

[Order experiments](../README.md) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52297797305) · [Counts](work.json) · [Solver](../../../../../scripts/pbqp_child_orders.cpp)

Two choices that affect branch and bound are which vertex to assign
next and which of its labels to try first. To separate them, hold
the vertex permutation fixed and give the second choice every advantage.
The control knows a complete optimum on each graph and tries those labels
first, without changing the initial incumbent, the integer bound,
duplicate elimination or the tie policy. Count expanded proper prefixes
including the root. This is a work comparison without a time measurement.

## Minimum work

Let P be the cost after the solver's nine single-coordinate starts,
O the optimum and B the lower bound on a partial assignment in the
same units. The root is always expanded. Every other proper prefix
satisfying B < P and B ≤ O must be expanded. Indeed its ancestors
pass those tests by monotonicity. At every stage the incumbent
is at least O, and the solver rejects ties with P but retains
ties with a strict improvement, for canonical label selection.

Trying an optimal path first attains this count. If P equals O,
the threshold is already final. Otherwise every prefix of the path
satisfies the two tests. Once the leaf is reached all further
decisions use the final threshold. The strict part is the classical
[critical subproblem condition](https://imada.sdu.dk/u/marco/Teaching/AY2019-2020/DM871/DTUsupplnotes020209.pdf#page=167).
The equality case here follows from the tie convention. Changing
the bound or using extra pruning changes the comparison.

## Replaying both sides

Use all 33 archived development graphs per model. The same 324
within-position Gram values supplement each cost table. Build a
guide for each of the 32 fixed vertex orders and the graph-specific
volume order. After folding the guide, exchange active labels in
place to prioritize an optimum. The table entries, vectors and
their cross terms move together. Check the first traversal's
objective and count against a second one seeded at O with the
original equality policy. All 2,178 checks passed.

| Traversal, summed prefixes | TAESD3 | TAEF1 |
|---|---:|---:|
| Physical order, ordinary children | 2,304,545 | 844,055 |
| Physical order, perfect children | 2,206,847 | 799,792 |
| Best single fixed order of 32 with perfect children | 1,177,732 | 609,968 |
| Volume, ordinary children | 456,468 | 363,104 |
| Volume, perfect children | 441,676 | 335,290 |
| Best of 32 per graph, perfect children | 564,848 | 278,077 |

The best single fixed order minimizes the sum separately for each
decoder, with the oracle active throughout. Volume beats that
control even with ordinary children. On TAEF1 choosing a different
fixed-library order retrospectively for every graph wins instead.
Pooling all 32 fixed orders per decoder, the mandatory share of
ordinary work is 96.19% and 94.32%. These figures concern the
specified 66 graphs and the tested library. They give no bound
on another factorization, vertex policy or different pruning rule.

## Reproduction

Run `python3 -B scripts/pbqp_child_check.py` from the experiment
root to verify the sample hashes and recompute the comparisons from
the integer counts. To regenerate the counts, build and run
`python3 -B scripts/pbqp_replay_sample.py` following the
[offline archive instructions](../../../../../docs/verification-archives.md).
The native check includes both traversals. Host-dependent
factorization changes can affect the counts. The minimum and the
constructive attainment are compared within each run.
