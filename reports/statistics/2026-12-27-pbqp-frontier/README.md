# Sharing exact search across equal activation volumes

[PBQP pilots](../2026-12-27-pbqp-applications/README.md) · [Block and resolution controls](../2026-12-27-pbqp-stages/README.md) · [Frozen source](../2026-12-27-pbqp-anchor/README.md)

## Result

Postpone the choice of how many inputs to compress at each resolution.
Sharing a feasible upper bound across all groups with the same total
volume eliminates most of the groups before search. This improves the
exact solver and a cheaper heuristic. The latter misses six optima on
TAESD and none on TAESDXL. The experiment determines the cost of a
certificate for the integer objective. It cannot certify output quality.

## Scope of the budget

An A4 input saves four bits per element relative to A8. One unit of
savings is four bits times the size of one input at the lowest resolution.
For 64-channel inputs with widths and heights doubling at each stage,
counts (a,b,c,d) save B = a + 4b + 16c + 64d units. The first three
counts are in 0…9, the last in 0…3. Every integer B in 0…381 is attainable.
Here B denotes exact savings. For a memory limit requiring *at least* B
units of savings one would instead take the suffix minimum across budgets.
Neither definition captures liveness, allocation granularity or peak SRAM.

Round the 30 single-site effects Gii + 2G0i and 435 interactions 2Gij
to the nearest integer after scaling by 10¹². Here G is the response Gram
matrix linked above. Entry zero is the all-A8 anchor. Its constant cost
is omitted. The worst-case perturbation of a plan from rounding the 465
coefficients is 232.5 × 10⁻¹² in unscaled units. The earlier stage study
rounds *after* folding, so its integer scores are separate.

A group is a subset of its inputs. Fold within-group contributions into
the unary cost of a mask and all cross-group terms into six pair tables.
The four variables have 512, 512, 512 and 8 options. A fixed count tuple
restricts each domain by population count. This gives 4,000 ordinary PBQP
instances with no budget penalty parameter. The union over one B is the
set of legal assignments for B. There are 2³⁰ assignments in total.

## Certificate and parallel schedule

1. Subtract every row minimum from its edge table and add it to the
   corresponding unary option. Repeat on the residual columns. Each
   assignment retains its cost and all residual interactions are nonnegative.
2. For each count tuple sum its four cheapest adjusted unary costs. This
   lower bound prices all as-yet unassigned choices. Sort tuples within
   each B by their bounds, and options within each count by unary cost.
3. Start with a feasible choice from the first tuple. Improve it by
   cyclic descent for the shared variant or leave it unchanged for the
   unrefined variant. Explore groups in order d,a,b,c. Replace each
   unary minimum by the selected cost and add edges to assigned groups.
   Each increment is nonnegative. Only the unary increment is ordered,
   so break on an excessive unary bound and continue on an excessive
   edge correction. Discard only strict excesses to keep lexicographic ties.
4. Send different B values to independent workers. Within B, skip any
   tuple whose bound is greater than the incumbent. This preserves the
   exact minimum over the union. Applying the same skip to local search
   preserves the best cost that separate descent could have produced.

## Main comparison

[Program](../../../scripts/pbqp_frontier.cpp) · [Independent score check](../../../scripts/pbqp_frontier.py) · [Workflow](../../../.github/workflows/pavt-frontier.yml) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52105312220) · [CPU](cpu.txt) · [Compiler](compiler.txt)

[TAESD](taesd-frontier.json) · [TAESDXL](taesdxl-frontier.json).
Median wall milliseconds for all 382 budgets from integer site coefficients,
including table construction, projection, indexing and search. Times end
before freeing the frontier workspace. CPU only, one AMD EPYC 9V45 host,
GCC 13.3.0, OpenMP. One warmup and 31 shuffled rounds. Each entry below
uses the same host and all budgets, including the trivial endpoints.

| Method | TAESD 1 thread | 4 threads | TAESDXL 1 thread | 4 threads |
|---|---:|---:|---:|---:|
| Exact per tuple with descent | 17.106 | 11.585 | 15.123 | 9.868 |
| Exact shared with descent | 2.206 | 1.585 | 1.909 | 1.398 |
| Exact shared without descent | 1.969 | 1.537 | 1.698 | 1.358 |
| Descent per tuple | 4.320 | 2.200 | 4.510 | 2.207 |
| Descent with shared screening | 1.389 | 1.131 | 1.294 | 1.095 |

At four threads, separate/shared paired median ratios with the same
initialization rule are 7.27 [7.15, 7.37] and 7.05 [7.03, 7.11].
Four versus one thread for shared search gives 1.39 and 1.36.
Intervals are bootstrap percentile ranges (2.5–97.5%, 5,000 resamples
of paired rounds), describing timing variation within the session.
Most of the saving comes from excluding work. The exact solution still
costs more than the screened heuristic.

| Structural or quality measure | TAESD | TAESDXL |
|---|---:|---:|
| Visited count tuples out of 4,000, shared | 542 | 509 |
| Probed options, separate | 6,021,083 | 5,017,692 |
| Probed options, shared | 349,350 | 275,209 |
| Budgets missed by the independent site knapsack | 231 | 211 |
| Budgets missed by first-tuple descent | 28 | 29 |
| Budgets missed by descent across all tuples | 6 | 0 |
| Largest full-descent excess, unscaled | 0.000004582643 | 0 |

All exact costs and masks agree with a separate traversal of all 2³⁰
assignments per decoder. Python recomputes their volume and quadratic
score from the original 30-site representation. The JSON files preserve
plans, costs, gap sums and maxima, per-round [fold, index, search] ns,
orders and paired ratios. The 382 points on one curve share one response
matrix. They are not independent models or timing replicates.

## Earlier controls and limitations

[First shared run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52105115649)
used a slower full-score descent and lacked a screened heuristic.
[Raw TAESD](first/taesd-frontier.json) and [raw TAESDXL](first/taesdxl-frontier.json)
show why comparing shared search only with unscreened descent is misleading.

The [fixed-resolution control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52104634259)
uses one to eight A4 sites at each of the first three resolutions and
one at the last. [Results](stream/summary.json), [TAESD](stream/taesd-budgets.json),
[TAESDXL](stream/taesdxl-budgets.json), [implementation](../../../scripts/pbqp_stage_stream.cpp).
Streaming right costs removes repeated table construction. A row-only
bound improves the sum of median scan times by factors 13.83 and 9.59
with one and four threads at matched concurrency. Every one of the
16 minima also follows from local descent. All 16 are development cases.
These are different objectives from the shared-volume frontier. Recheck
actual decoder outputs before drawing application conclusions.
