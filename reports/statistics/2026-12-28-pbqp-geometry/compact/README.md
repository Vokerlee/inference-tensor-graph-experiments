# Which data should a residual PBQP producer retain?

[Geometry study](../README.md) · [Capture and replay](https://github.com/Vokerlee/tensor-inference-experiments/blob/e4c626e99a148e7a5b7dccaeaf83dd0c55ec20f8/.github/workflows/pbqp-gram.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52208449664) · [TAESD3](taesd3/search.json) · [TAEF1](taef1/search.json)

## Finding

For each decoder a new fit retains channel (23j) mod 64 of each
convolution j = 0,...,32. These 66 positions belong to the development
set. All solvers use the **same physical vertex order**, four workers,
the same rounded tables, and the same tie rule. Each must match all
three stored costs and all 27 label choices. Counts below are expanded
proper prefixes including the root. The controls are specific completions
for one bound. They are not lower bounds on table-only solvers.

| Information for the guide | Extra 64-bit entries per graph | TAESD3 | TAEF1 |
|---|---:|---:|---:|
| Original factor and field | 5,257 | 2,304,544 | 844,052 |
| Symmetric blocks | 324 | 2,304,545 | 844,055 |
| Only squared lengths | 72 | 1,269,617,560 | 1,180,916,064 |
| Pair SVD | 0 | 1,099,328,826 | 971,880,430 |
| Uniform shift | 0 | 1,275,912,397 | 1,186,974,453 |

The original trace contains a scale, 72 coordinates of the center and
a dense 72 × 72 upper triangular array with explicit zeros. Packing its
triangle would require 2,701 entries including the scale and center.
The proposed blocks take 2,592 bytes in either comparison. The common
2,997-entry PBQP table is separate. These counts exclude validation
records, container overhead and compression. The reader reconstructs a
working factor. There is no reduction in deployed decoder bytes or
guarantee that reconstruction is faster than loading an available factor.

## Why this information suffices

Use the zero label as the origin. Let G be the Gram matrix of the eight
nonreference changes per position in integer objective units. The pair
tables already provide twice each cross-position entry, rounded to the
nearest integer. Store the same representation for the upper triangle of
each within-position block. The unary entry minus the corresponding
diagonal of G gives twice the linear term. For unconstrained positive
definite G, small changes to all 324 within-position entries can be
absorbed by changing the linear term at fixed tables. The extension to
real vectors changes even though discrete costs stay fixed.

Each reconstructed matrix entry loses at most 1/4 unit from rounding.
The resulting symmetric error has spectral norm at most 72/4. The
implementation adds a diagonal guard of at least 19 before factorization.
It checks the captured unrounded matrix against the reconstruction with
a 0.251-unit tolerance. The integer search restores each table exactly.

The norms-only and uniform controls set other within-site entries to
zero and repair positive semidefiniteness with the smallest nonnegative
uniform diagonal shift. For the SVD control, write a cross block as
U diag(s) V-transpose. Add U diag(s) U-transpose and V diag(s) V-transpose
to the respective diagonal blocks. This gives a positive semidefinite
completion by construction. None of these controls uses the missing
inner products. If a near-null direction makes the center exceed the
integer guide limit, the reader increases its guard using the squared
norm of the field. This occurred on 33 and 31 graphs with lengths or a
uniform shift, on one graph per model with SVD and on none with blocks.
Guards affect the bound. The effects of guard and completion on work
are not isolated from each other.

## Replay without neural-network dependencies

Use Python 3.12 and NumPy 2.5.4. No model weights, training data or
PyTorch installation are needed for this replay. From the repository root

```sh
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared \
    scripts/pbqp_pivot.cpp -o orders.so
root=reports/statistics/2026-12-28-pbqp-geometry/compact
for model in taesd3 taef1; do
    OPENBLAS_NUM_THREADS=1 python3 -B scripts/pbqp_gram.py \
        "$root/$model/sample.npz" "$model-replay.json"
done
```

Each NPZ contains integer arrays called `tables`, `blocks` and `target`.
The last is validation data only. It holds three decisions, each encoded
as a cost and nine labels, followed by the reference prefix count.
Wall times in the JSON are single executions, not a timing study.
Different factorizations can change prefix counts. The replay verifies
exact decisions, independently of timing and traversal counts.
