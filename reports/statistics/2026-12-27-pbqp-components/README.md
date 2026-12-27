# Which binary choices survive in exact layer allocation?

[Captured costs and masks](../2026-12-27-pbqp-order/README.md) ·
[File constraint](../2026-12-27-pbqp-metadata/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Two exact CPU planners and an independent count recurrence agree on
all 66 captured layer objectives. OR-Tools CP-SAT also proved the
minima when given per-row costs. The screened assignment matched
all 38,016 archived bits before rounding the original costs.
This is a cost and time result for the allocation stage. It does
not measure encoder, candidate generation or preview speed.

## Why some decisions can be excluded

With an **upper bound** on the number of upgrades, a cheapest set
of minimum cardinality has a strictly negative marginal for every
member. Otherwise we can drop that member at no penalty. For unary
cost aᵢ and pair cost bᵢⱼ define

    hᵢ = aᵢ + Σⱼ min(0,bᵢⱼ).

This is a lower bound on the marginal of i. Exclude i if hᵢ ≥ 0.
When j is also selected, its contribution is fixed. Exclude the
pair if max(hᵢ,hⱼ) + max(0,bᵢⱼ) ≥ 0. While visiting increasing
subsets, replace the pessimistic contribution of all earlier
positions by their exact contribution. These exclusions hold for
every capacity. Requiring exactly 92 selections would invalidate
the drop argument.

Each worker produces a row curve covering capacities zero to nine.
The sum of the preferred unconstrained counts determines whether
rows interact through the limit. If this sum is at most 92, their
unconstrained minima already attain a global lower bound. Otherwise
combine curves by dynamic programming. Querying the unconstrained
counts is necessary. A slack solution at one capacity alone does
not prove that all row minima fit.

## Replay

The input has 33 layers per file, each with 64 independent rows of
nine binary decisions before the shared constraint. Round each of
the 2,880 coefficients of one layer to the nearest multiple of
10⁻¹². The maximum absolute objective change per assignment is
1,440 × 10⁻¹² in exact rounding arithmetic. Comparing two assignments
can double this amount. Independently rescore the returned bit masks
and compute a reverse, exact-cardinality recurrence using every row
pattern. CP-SAT receives the independently enumerated row tables
after removing higher counts with no strictly lower cost. Its single
worker has two seconds per layer. Its times exclude row construction
and are not used in the acceleration ratios.

| Input | Subsets visited out of 1,081,344 | Layers needing allocation | Mask changes | CP-SAT optima |
|---|---:|---:|---:|---:|
| TAESD3 | 31,100 | 14 of 33 | 0 | 33 |
| TAEF1 | 15,472 | 4 of 33 | 0 | 33 |

## Matched timing

Median milliseconds over 31 shuffled rounds after one warm-up, on
two EPYC 7763 hosts. Each round solves a sequence of 33 complete
layers with parallelism only across rows. The scan baseline reuses
prefix and interaction sums when adding the highest selected bit.
The check skips the capacity recurrence only when all row minima fit.

| Method | Workers | TAESD3 | TAEF1 |
|---|---:|---:|---:|
| Scan, always combine | 4 | 3.225 | 3.300 |
| Scan, check | 4 | 2.092 | 1.520 |
| Screen, always combine | 4 | 2.271 | 2.286 |
| Screen, check | 4 | 1.130 | 0.489 |
| Scan, check | 1 | 5.344 | 4.692 |
| Screen, check | 1 | 1.861 | 1.012 |

With the capacity check in both four-thread methods, screening gave
median paired ratios of 1.85 and 3.14. For the screened method with
the check, four workers gained 1.65 and 2.08 over one. Against
always combining the unfiltered subsets the four-worker ratios were
2.85 and 6.81. All these intervals of work are much shorter than
fitting the proposals. The 33 CP-SAT solves totaled 493.6 and
109.3 ms after external construction of the row profiles.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52149885231) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/31bf258bdc9f8620058fc638434914f47342678b/.github/workflows/pavt-components.yml) ·
[Engine](https://github.com/Vokerlee/tensor-inference-engine/blob/067a64dbc6e19a9a9c42d6376a884d247c5b45fe/docs/binary-quadratic-block.md) ·
[Benchmark](../../../scripts/pbqp_capacity.cpp) · [Verification](../../../scripts/pbqp_capacity.py) ·
[TAESD3](taesd3/solver.json) · [TAEF1](taef1/solver.json).
