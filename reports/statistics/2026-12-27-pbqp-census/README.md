# Complete enumeration of archived convolution decisions

[Residual search](../2026-12-27-pbqp-squares/README.md) ·
[Original proposals](../2026-12-27-pbqp-rotations/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Every archived integer optimum survived a separate exhaustive search
over all nine labels at all nine positions. We inspected **102,279,009,096**
assignments across 264 records. These records contain **226 distinct
cost tables**. We counted identical costs only once for the breakdown
below. No assertion about timing uses the repetition of those tables.

| Decoder | Saved rows | Distinct tables | Unique optimum | Descent optimal | Descent suboptimal |
|---|---:|---:|---:|---:|---:|
| TAESD3 | 132 | 96 | 70 | 84 | 12 |
| TAEF1 | 132 | 130 | 77 | 112 | 18 |
| Combined | 264 | 226 | 147 | 196 | 30 |

In the last 30 problems, between 1 and 6,924 of 387,420,489 label
vectors improved on descent from all nine starts. The median was 31.5.
For four tables exactly one vector improved the incumbent. This count
describes the label space, including labels that encode the same weights.
It does not estimate how often a directed search will find an optimum.

## Independent check

Use all 33 archived rows per trajectory and model. The first three
trajectories fit intact proposals, descent and exact solutions. The
fourth repeats exact fitting on the machine used for the residual
bound. Row selection was fixed before enumeration. For each zero-based
layer index l the selected output is 23l modulo 64. Verify the three
stored assignments by direct gathering from the 2,997 cost entries.
Use SHA-256 on those signed 64-bit entries to count distinct tables
independently of the stored results.

The checker never loads the production optimizer. Partition the nine
variables into three consecutive triples a, b and c. Each has 729
states. Construct three integer matrices P(a,b), Q(a,c) and R(b,c).
Accumulate every cross-triple term in the corresponding matrix.
Add all terms internal to a and b to P and all terms internal to c
to Q. The sum reads each unary and each pair cost exactly once.
Scan the entire Cartesian product and record the minimum, equality
count at the archived value, and counts below and at the descent cost.
There is no bound, elimination of identical alternatives, early exit or
change of integer units. Four OpenMP threads split the first index.
We checked all counters with a Python loop over the first three labels
at every site on one problem per source and decoder.

This includes all six original OR-Tools CP-SAT checks with a five-second
limit. They correspond to layers 0, 16 and 32 of the exact trajectory
in the first archive. All six descent costs were already optimal.
Their label multiplicities were 6, 1, 2 and 2, 2, 1, respectively.
The earlier external timeouts concern proof of optimality. They do
not establish poor solution quality. No timing ratio is inferred.

## Reproduction

[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/57183d54bfe2d5a20dc63698373a76e454d09174/.github/workflows/pavt-enumerate.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52159294083) ·
[Block assembly](../../../scripts/pbqp_census.py) ·
[Exhaustive scan](../../../scripts/pbqp_census.cpp) ·
[TAESD3](taesd3/census.json) · [TAEF1](taef1/census.json).

Use NumPy 2.5.4 and a C++20 compiler with OpenMP. No model download
is needed. From the repository root:

```bash
g++ -std=c++20 -O3 -march=native -fopenmp -fPIC -shared scripts/pbqp_census.cpp -o census.so
for model in taesd3 taef1; do
    python -B scripts/pbqp_census.py reports/statistics "$model" "census-$model"
done
```

All counts refer to the archived integer objectives. The audit does
not certify a network optimum or all 4,224 layer decisions.
