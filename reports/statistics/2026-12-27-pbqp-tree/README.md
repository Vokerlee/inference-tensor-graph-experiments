# Exact prefix pruning inside continuous-suffix rounding

[Feedback and quality](../2026-12-27-pbqp-feedback/README.md) ·
[Fixed-neighbor passes](../2026-12-27-pbqp-prefix/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Use the triangular search for the mixed feedback pass. At four threads
it reduced median search cost by a factor of 10.12 or 8.18 against
enumerating all labels and by 4.23 or 3.62 against eliminating just
the last integer. The entire files have the same SHA-256 values as
the two mixed block files in the feedback study. These are preparation
times. Neither the file size nor decoder latency changes.

## What was pruned?

The feedback problem at one group is to minimize ||s Uᵀz−r||² for
an upper triangular four by four block U, step s and residual target r.
Each coordinate of z permanently fixes one more squared residual.
The cumulative sum is therefore a lower bound for all continuations.

Generate the union of the two code families without aliases. Until
two nonzeros are occupied the next integer can be in [−7,7]. After
that the remaining range is [−3,3] if all earlier positions are dense
and zero otherwise. Begin at the nearest allowed integer to the zero
of the next residual. On either side, prune all further integers once
the partial loss is strictly greater than the incumbent. Keep ties for
lexicographic comparison. This can still visit the entire set in the
worst case. It does not certify the minimum over a complete layer.

For a unit diagonal identity block, s=1 and r=(4,1,1,1), starting
with 4 forces a two-slot code. Its best possible cost is 2. Starting
with 3 permits (3,1,1,1) of cost 1. Starting with 2 costs at least 4
regardless of the remaining entries. The search must revisit an
initially inferior first coordinate, but can prune entire subtrees.

## Matched trials

Each file requires 33 convolutions × 64 rows × 144 groups = 304,128
decisions. An instrumented pass counted attempted prefix extensions
(including immediately rejected ones) and complete codes surviving
the bound. Instrumentation is disabled in all timed runs.

| Decoder | Prefix attempts | Per group | Surviving leaves | Per group |
|---|---:|---:|---:|---:|
| TAESD3 | 9,714,938 | 31.94 | 368,778 | 1.21 |
| TAEF1 | 10,549,419 | 34.69 | 371,081 | 1.22 |

A prefix step, a complete label and an analytic last-coordinate trial
perform different work. Do not divide their counts to estimate speed.

All three methods use the same factors, feedback order, FP64 values,
row partitioning and tie rule. The exhaustive and conditional versions
expand a four-coordinate quadratic and reuse partial sums. They visit
3,751 labels including aliases or 433 prefixes per decision. The
bounded version works directly with the triangular residual. Integer
vectors and update counts match before the optional row fallback on
each invocation, despite the different arithmetic orders. The engine
test also enumerates all 3,393 distinct vectors on 257 small problems.
Floating-point ties on other inputs may differ.

Median milliseconds over 11 sums of 33 layer times. Ratios are
medians of paired ratios against the four-thread tree. Brackets give
95% intervals from 5,000 resamples of the 11 pairs.

| Method | Threads | TAESD3 Xeon 8573C | Ratio | TAEF1 EPYC 7763 | Ratio |
|---|---:|---:|---:|---:|---:|
| Enumerate | 4 | 736.59 | 10.12 [10.08, 10.17] | 708.20 | 8.18 [8.09, 8.37] |
| Conditional | 4 | 309.44 | 4.23 [4.21, 4.27] | 310.54 | 3.62 [3.58, 3.70] |
| Tree | 1 | 173.58 | 2.39 [2.38, 2.39] | 181.17 | 2.12 [2.09, 2.15] |
| Tree | 4 | 72.76 | 1 | 85.75 | 1 |

The timer includes OpenMP startup, row updates and the feedback
residual. Workers own disjoint rows. Each layer has one warm-up
followed by 11 shuffled rounds. The two checkpoints ran on different
host types. Intervals describe variation within a hosted run.

| Including process and input/output | TAESD3 ms | Ratio | TAEF1 ms | Ratio |
|---|---:|---:|---:|---:|
| Enumerate, four workers | 1194.25 | 2.24 | 1300.88 | 1.91 |
| Conditional, four workers | 766.34 | 1.46 | 908.53 | 1.33 |
| Tree, one worker | 605.71 | 1.14 | 755.73 | 1.11 |
| Tree, four workers | 529.95 | 1 | 677.99 | 1 |

This second boundary includes packing arrays, creating a child for
each layer, transferring data through pipes and reading results.
Neither timer includes the shared factor preparation, measured once
at 630 and 640 ms, calibration images, fitting initial steps, loss
checks, file writing or inference. The solver is now a small part
of the overall export cost. Repeated process startup can dominate it.

## Reproduction

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52138656014) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/b4d5bcd791d67a1439a060789a87ff66bdd56b9e/.github/workflows/pavt-tree.yml) ·
[Benchmark](../../../scripts/pbqp_triangular.py) ·
[Engine](https://github.com/Vokerlee/tensor-inference-engine/blob/7a21a9d790a2533231a2a06411225c83d890d3e2/include/tensor_inference_engine/quartet_minimum.hpp) ·
[TAESD3](taesd3/) · [TAEF1](taef1/).

Trials and visits contain nanoseconds. In summary.json, search_ns
and process_ns identify the original counters but the ms arrays and
medians are converted to milliseconds. The summary hash matches
hybrid_block.file_hash in each feedback report's fits.json.
