# Can profile bounds find all optima from scratch?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Prior suffix search](../2026-12-27-pbqp-groups/README.md) ·
[Independent verifier](../2026-12-27-pbqp-envelope/README.md).

**Decision.** Use two levels of search on the large surviving products.
With six groups of convolution inputs and three widths, the four-thread
paired median time ratio is 65.14 [64.10, 66.87] relative to our exact
one-level suffix search. With four groups and two widths the extra
index can waste time. These are CPU planning times after calibration.

## Why this differs from verification

The solver knows no target costs or plans. At each budget an independent
worker starts with infinite cost. A coarse option for a group stands for
all its surviving assignments that save the same number of bits.
Each unary cost becomes its minimum in that bucket. Each pair entry
becomes the minimum over the two indicated buckets. This yields a
smaller volume-constrained PBQP. The minima need not be compatible,
so a solution to it can only supply a lower bound.

Use the same ordered suffix algorithm on the smaller tables. Whenever a
complete profile can still match or improve the current feasible cost,
recover the detailed assignments by selecting group masks in descending
volume order. Replace a unary minimum by the selected value. For each
interaction replace the bucket minimum by a minimum at the first fixed
endpoint, then by the actual entry. Each replacement adds a nonnegative
amount. Only fully specified assignments can set an upper bound. Ties
remain searchable for deterministic lexicographic recovery. A projected
minimum by itself is never reported as a solution.

This restricts search exactly. For any assignment its projected cost
cannot exceed its actual cost. Each refinement restores original terms
without decreasing the bound and at full depth gives exactly the
original objective. Discarding a branch strictly above a feasible cost
therefore cannot lose any minimizer. This argument also holds for signed
tables. It does not bound the number of opened profiles in the worst case.

## Same machine, identical plans

Median milliseconds from signed integer coefficients to complete curves
on AMD EPYC 9V45. Each variant builds fresh groups, applies identical
exchange tests, constructs its tables and returns all mask assignments.
Solver time excludes process startup, parsing, calibration, graph
verification and inference. The base method uses the same weighted
suffix bound, ordering and task scheduling directly on the full domains.
The two ratios are medians of paired ratios. The first fixes four CPU
threads and changes the algorithm. The second fixes the new algorithm
and changes the team size from one to four.

| Model | Widths | Base 1 | Base 4 | Profile 1 | Profile 4 | Base 4 / profile 4 [95%] | Profile 1 / 4 [95%] |
|---|---:|---:|---:|---:|---:|---|---|
| [TAESD3](taesd3-2.json) | 2 | 0.103 | 0.087 | 0.111 | 0.093 | 0.94 [0.91, 0.97] | 1.19 [1.15, 1.23] |
| [TAESD3](taesd3-3.json) | 3 | 1.187 | 0.856 | 0.736 | 0.614 | 1.39 [1.38, 1.41] | 1.20 [1.18, 1.21] |
| [TAEF1](taef1-2.json) | 2 | 0.130 | 0.104 | 0.125 | 0.104 | 1.00 [0.99, 1.01] | 1.22 [1.18, 1.24] |
| [TAEF1](taef1-3.json) | 3 | 1.171 | 0.812 | 0.733 | 0.589 | 1.38 [1.36, 1.40] | 1.24 [1.24, 1.25] |
| [TAEQI2_1](taeqi2_1-2.json) | 2 | 0.077 | 0.068 | 0.074 | 0.068 | 1.01 [1.00, 1.01] | 1.09 [1.08, 1.11] |
| [TAEQI2_1](taeqi2_1-3.json) | 3 | 1.198 | 0.756 | 0.566 | 0.493 | 1.52 [1.51, 1.55] | 1.14 [1.13, 1.15] |
| [TAESANA](taesana-2.json) | 2 | 11.452 | 5.094 | 1.432 | 0.819 | 6.15 [5.60, 6.34] | 1.57 [1.47, 1.62] |
| [TAESANA](taesana-3.json) | 3 | 1214.267 | 593.345 | 15.625 | 9.145 | 65.14 [64.10, 66.87] | 1.58 [1.56, 1.75] |

For ternary TAESANA the baseline checks 237,639,817 branches. The new
method inspects 1,138,707 options across both levels. Counts include
the first rejected candidate in a sorted list. Four-thread median
components for the new method are 4.15 ms for the common model,
0.89 ms for indexing and 3.90 ms for traversal. Medians do not add.
The paired serial ratio for the same graph is 77.73 [75.93, 87.21]
when comparing the two methods on one thread. Much of the gain comes
from pruning rather than the number of threads. Neither time measures
a GPU, decoding speed or total profiling cost.

## Replay

[Code](../../../scripts/pbqp_profiles.hpp) ·
[Driver](../../../scripts/pbqp_profiles.cpp) ·
[Checks](../../../scripts/pbqp_profiles.py) ·
[Workflow](../../../.github/workflows/pavt-profiles.yml) ·
[Run 52118107982](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52118107982)
at `ab298eacba9c21628384fbeba036b4bc9e828a0d`.

One randomized warm-up quartet precedes 31 measured quartets (15 for
ternary TAESANA). Resample paired ratios 5,000 times for percentile
intervals on their median. Each JSON holds the randomized execution
sequence, probes (0 for base, 1 for two levels), nanosecond phase
triples, result hash and intervals. The checker uses reference plans
only for comparison after the executable returns. It verifies all
7,280 plans, volumes and costs against the original coefficients and
the separately verified curves. CPU and compiler appear in [cpu.txt](cpu.txt)
and [compiler.txt](compiler.txt). See the [decoder evaluation](../2026-12-27-pbqp-uniform/README.md)
before interpreting improvements in predicted error.
