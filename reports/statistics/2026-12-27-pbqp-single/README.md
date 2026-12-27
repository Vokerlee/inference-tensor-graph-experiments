# When the user needs only one precision plan

[Application map](../2026-12-27-pbqp-applications/README.md) ·
[Full curves](../2026-12-27-pbqp-profiles/README.md) ·
[Independent minima](../2026-12-27-pbqp-envelope/README.md) ·
[Model fidelity](../2026-12-27-pbqp-uniform/README.md)

## Which number should an application use?

The 65.14-fold median improvement for ternary TAESANA concerns the
entire cost curve at four threads. For a fresh request at a known
capacity, both solvers spend most of their time constructing tables.
In the present one-thread experiment at an average of six bits,
the same algorithmic change costs 8.52 ms instead of 12.51 ms
(1.465-fold, 95% paired interval 1.462–1.470). Use this second
comparison for a single request. Different hosts and team sizes
preclude attributing the entire difference to query count.

All 24 requests use the same archived graphs and integer costs.
The two solvers select the same assignments as the independently
verified curves, including ties. Use the profile index for the
largest three-width problem. There is little reason to build it
for one query on the smaller binary instances. Measuring activations
from a network remains a separate and much larger cost.

## Design

For each decoder and choice set, ask for a quarter, half and three
quarters of the maximum possible saving, rounding down to an integer.
This selection predates the timing comparison. Use the original
two-width (A8/A4) or three-width (A8/A6/A4) response table.
On each request reconstruct the grouped instance from those coefficients,
apply the same dominance tests and build the suffix tables. Search
only the target, retaining the original implementation's indexing over
reachable remaining volumes. There is no reuse of a previous solution.
The measurement ends after the solver returns the cost and choices.
It excludes stream parsing, writing the answer and destruction of the
common grouped instance.

One CPU thread on AMD EPYC 7763. Each graph gets one warm-up and
21 measured rounds. Each round shuffles the six method/target pairs
(seed 281). Below are medians in milliseconds per query at the middle
saving and the range of paired median direct/profile ratios across
all three targets. Values above one favor profile search.

| Model | Widths | Direct, ms | Profile, ms | Ratio range | CP-SAT optima / 3 |
|---|---:|---:|---:|---:|---:|
| TAESD3 | [2](taesd3-2.json) | 0.099 | 0.102 | 0.976–0.980 | 3 |
| TAESD3 | [3](taesd3-3.json) | 0.871 | 0.703 | 1.237–1.242 | 3 |
| TAEF1 | [2](taef1-2.json) | 0.112 | 0.110 | 1.027–1.034 | 3 |
| TAEF1 | [3](taef1-3.json) | 0.798 | 0.664 | 1.201–1.210 | 3 |
| TAEQI2_1 | [2](taeqi2_1-2.json) | 0.082 | 0.082 | 0.992–1.004 | 3 |
| TAEQI2_1 | [3](taeqi2_1-3.json) | 0.699 | 0.608 | 1.150–1.165 | 2 |
| TAESANA | [2](taesana-2.json) | 0.850 | 0.706 | 1.201–1.209 | 3 |
| TAESANA | [3](taesana-3.json) | 12.507 | 8.519 | 1.453–1.465 | 0 |

## Independent optimizer

OR-Tools CP-SAT 9.15.6755 receives the same list of surviving assignments
per group without charge. The site variables are linked to Boolean
labels. Products use explicit Boolean multiplication constraints.
It minimizes the same signed integer objective at the specified budget.
No solution hint, incumbent cutoff or precomputed cost is supplied.
Use one worker, seed 97 and a four-second solve limit with model
construction outside the limit. This differs from the earlier
[unfiltered decision test](../2026-12-27-pbqp-uniform/README.md).

Across 24 separate solves, CP-SAT proved 20 optima matching the
recorded costs. Three solves returned feasible assignments without
a proof and one returned UNKNOWN. For ternary TAESANA the statuses
were FEASIBLE, UNKNOWN and FEASIBLE in increasing budget order.
The remaining FEASIBLE case was the middle TAEQI2_1 ternary query.
We checked the budget and recomputed each returned cost. Each CP-SAT
optimization ran once. Time limits are censored observations. They
are not speedup measurements or proof that a different encoding of
the same task would fail.

## Reproduce and inspect

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52132199466) ·
[Workflow at the measured revision](https://github.com/Vokerlee/tensor-inference-experiments/blob/9281aa899d96de6ab7f06acc685a78319d5ea28e/.github/workflows/pavt-single.yml) ·
[Native query](../../../scripts/pbqp_single.cpp) ·
[Controls](../../../scripts/pbqp_single.py) ·
[Compiler](compiler.txt) · [CPU](cpu.txt) · [Packages](environment.txt).

Each direct or profile record gives common construction, solver-specific
indexing, traversal (all in ns), then visited options. Indexing and
traversal times can include different internal allocation lifetimes.
The reported ratio is the median of 21 per-round ratios. Its interval
uses 5,000 paired resamples, seed 108. A proof concerns only the fitted
objective. At the six-bit target the simpler unary plan had lower
measured decoder error on every model.
