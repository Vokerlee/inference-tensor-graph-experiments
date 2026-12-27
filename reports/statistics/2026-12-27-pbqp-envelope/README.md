# Can we verify all 7,280 integer minima without rerunning the solver?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Claimed curves](../2026-12-27-pbqp-groups/README.md) ·
[CP-SAT and measured quality](../2026-12-27-pbqp-uniform/README.md).

**Yes for these eight fitted graphs.** All claimed assignments have the
required volume and claimed cost. A separate implementation excluded a
strictly better assignment at every volume, including the nine points
where the external solver timed out. It also recovered a better plan
after raising one submitted cost by one unit on each graph. This is
independent code, with the same model assumptions and the same underlying
exchange inequality. It does not validate the prediction of image error.

## How to check the claim

1. Reconstruct the coefficients independently from the measured Gram
   matrices, with the original integer scale. Rescore each proposed
   assignment in site coordinates. This establishes an upper bound U(b)
   for each reachable total saving b.
2. Enumerate *all* assignments of each equal-volume group separately.
   Compare local assignments linked by a two-site equal-volume exchange
   in both directions. Use exact local costs and independent extrema of
   the change over each external site. Strict dominance is required.
   No optimal plan can use a discarded assignment. This implements the
   same mathematical condition as the solver with different indexing,
   explicit enumeration and no early prefix cuts.
3. Group the remaining assignments by their local saving. A profile is
   one saving per group. For every profile, sum the minima of each unary
   term and each cross-group table restricted to the indicated savings.
   The sum is a lower bound even if different minima require incompatible
   assignments. Discard a profile when the sum is at least U(b).
4. Otherwise, fix groups in order of decreasing activation volume. Replace
   a table minimum by its row minimum once the first endpoint is known,
   and by the actual entry once both are known. Replace a unary minimum
   by the selected value. Every increment is nonnegative, so a branch
   can stop as soon as the bound reaches U(b). At a leaf the value is
   exact. This traversal uses neither the solver's suffix index nor its
   cost redistribution. It only has to detect strict improvements.

## Results

| Graph | Widths | Budgets | Profiles | Opened | Inner candidates inspected |
|---|---:|---:|---:|---:|---:|
| [TAESD3](taesd3-2.json) | 2 | 382 | 4,000 | 323 | 1,927 |
| [TAESD3](taesd3-3.json) | 3 | 763 | 48,013 | 759 | 8,216 |
| [TAEF1](taef1-2.json) | 2 | 382 | 4,000 | 311 | 2,316 |
| [TAEF1](taef1-3.json) | 3 | 763 | 48,013 | 724 | 9,247 |
| [TAEQI2_1](taeqi2_1-2.json) | 2 | 112 | 4,000 | 74 | 512 |
| [TAEQI2_1](taeqi2_1-3.json) | 3 | 223 | 48,013 | 330 | 2,019 |
| [TAESANA](taesana-2.json) | 2 | 1,552 | 400,000 | 1,466 | 34,888 |
| [TAESANA](taesana-3.json) | 3 | 3,103 | 17,332,693 | 8,213 | 459,274 |

An opened profile requires a search over local assignments. Inner visits
include rejected candidates. They do not include building the local
domains or traversing profiles. On the largest graph, Python preparation
took 318 ms and the single verifier invocation with input transfer took
68 ms. These are one-off checks supplied with incumbents. Their times
are unsuitable for benchmarking a search from scratch.

## Replay

[Workflow](../../../.github/workflows/pavt-envelope.yml) ·
[Preparation and injected error](../../../scripts/pbqp_envelope.py) ·
[Standalone verifier](../../../scripts/pbqp_envelope.cpp) ·
[Run 52117716719](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52117716719)
at `d142796052d0fa10b9f901d6fd9ac756d19518d2`.
The negative control adds one to the ceiling at the middle budget after
scoring the witnesses. The verifier returns a strictly better assignment
which the driver checks in the original problem. Both input streams are
identified by SHA-256. See [CPU](cpu.txt), [compiler](compiler.txt) and
[packages](environment.txt). No previous solver header is required.
