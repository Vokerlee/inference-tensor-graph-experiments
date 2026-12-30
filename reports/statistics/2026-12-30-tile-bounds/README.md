# Which tile choices preserve a two-chunk obstruction?

[Fixed predictions](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/bf6c8bf34043b387dc7ceee483be4764ad6b54de/data/tile-bounds-20261230/README.md) ·
[Result](tile-bounds.json) · [Integer witnesses](tile-witnesses.npz) ·
[CPU verification](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52752673197) ·
[Model card](../../../models/tinyvit-11m/README.md)

## Decision

The prediction for **every triple** held only in block 1.
No individual output tile or pair passed the sufficient test.
Allowing arbitrary ordering and independent coefficient selection
by tile leaves a lower bound of 10 and 12 tile visits respectively
if the input byte program and gains are shared. If these too can
change independently by tile, this test only gives the baseline
eight. The latter is not evidence that eight can be achieved.

The [value delivery record](../2026-12-30-value-delivery/README.md)
supplies the signed W4 coefficients. The [scale comparison](../2026-12-30-scale-tiling/README.md)
supplies the observed masks and full-rank checks. All computations here
reuse the same two 448 by 448 value matrices. No new model execution or
quality observation is involved.

## Certificate

Row tiles 0, 1, 2 and 3 contain 128, 128, 128 and 64 consecutive
rows in their original order. Each witness H is an integer matrix.
For a row subset with weight matrix W, every diagonal entry of H W
exceeds the sum of its nine largest off-diagonal magnitudes. Any
nonzero dependence on at most ten columns would contradict this
at the coordinate of largest magnitude. The check uses signed 64-bit
integers with a per-entry absolute bound of 448 × 7 × 32768.
The reported margin is the smallest positive gap across the 448 rows
of H W. Its magnitude depends on scaling and is not an accuracy metric.

| Block | Tiles | Rows | Projection updates | Minimum integer margin |
|---|---|---:|---:|---:|
| 0 | 012 | 384 | 3 | 15461 |
| 1 | 012 | 384 | 2 | 593 |
| 1 | 013 | 320 | 7 | 6366 |
| 1 | 023 | 320 | 6 | 6817 |
| 1 | 123 | 320 | 11 | 679 |

In the remaining triples for block 0, one row failed after the
128-update cap in each case. Each failed subset is in the JSON,
including the number of failed inequalities and minimum margin.
A nonpositive margin leaves independence open.

## What is actually bounded

The two-chunk program covers the entire signed byte domain of each
admitted mask, with four groups of 112 and 256 slots per chunk.
A single scale applies to each partial vector. The assignment argument
in the fixed prediction needs at most 14 exceptional trees when every
ten columns are independent. This is less than the 16 slots missing
at an unbalanced threshold split. Each admissible joint choice then
serves only masks with fixed relative exponents inside some balanced
partition of the groups.

In block 0 there are three distinct masks with three raised groups
and one uniform mask. They require four joint choices. In block 1
the two-raised masks occupy all three complement classes, which can
also cover the uniform mask. Four three-raised masks need another
four choices. These can absorb the two singleton masks by inclusion.
This gives seven. These counts apply to each certified row set.

For a total of r visits to two disjoint banks at a tile there are at
most floor(r²/4) ordered pairs of matrices. Multiply these counts over
each certified row set, including the full matrix. The product must
reach the corresponding joint count if byte programs and gains are
shared. The smallest total visits satisfying those necessary inequalities
are 10 and 12. Full-matrix constraints alone give 10 and 11. The
listed minimizing counts in the JSON are solutions of this numerical
relaxation, not executable schedules. Requiring just singleton checks
for unrelated programs gives no improvement on two visits per tile.

No timing, activation traffic or accuracy conclusion follows from
these visit counts. Reopen for a different source interface or a
different reason to control the input program across tiles. Do not
turn a failed witness search into a low-rank claim.

## Replay

From the repository root with Python 3.12.16 and NumPy 2.5.4:

```sh
python -B scripts/tile_bounds.py reports/statistics/2026-12-30-tile-bounds --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B scripts/tile_bounds.py /tmp/tile-bounds
```

[Runner and verifier](../../../scripts/tile_bounds.py) ·
[Hosted workflow](../../../.github/workflows/tile-bounds.yml).
Verification reads the original signed byte file, checks its digest
and uses the stored integer witnesses without a floating solve.
Regenerating a floating candidate can give different rounded entries
on another platform. Its validity is determined by the integer check.
