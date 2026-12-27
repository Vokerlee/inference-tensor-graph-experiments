# A shared value sum changes a guarantee but does not select a width

[Fixed test](https://github.com/Vokerlee/tensor-inference-experiments/blob/5fb2d7bbd4bcebd0206d43754e74630ea4267ac6/data/shared-value-sum-20261227/README.md) ·
[Encoders](../../../scripts/normalized_rows.py) · [Integer audit](../../../scripts/verify_row_bounds.py) ·
[Receiver](../../../scripts/shared_value_replay.py) · [Data](shared-value-sum.json) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52050330246)

**Decision.** Reject a standalone 16-bit fixed-unit substitution.
The predicted worst-case advantage holds, but typical output
error rises on this archive. At full peak-dependent resolution
a shared sum helps even with ordinary nearest rounding. Selecting
between two rounds does not improve the aggregate comparison.

## Independent finite checks

For n positions and a signed magnitude limit H, use probabilities
proportional to (2H, 1, ..., 1). Enumerate every signed code row
and signed value column. Group exact targets by dot product and
take half the largest within-group target width. This is the best
possible maximum error at that code row, even with arbitrary
postprocessing. Minimize over rows and divide by value range 2H.

| n | H | Row and column pairs | Best error |
|---:|---:|---:|---:|
| 2 | 1 | 81 | 1/6 |
| 2 | 3 | 2,401 | 1/14 |
| 3 | 2 | 15,625 | 1/6 |
| 3 | 3 | 117,649 | 1/8 |
| 4 | 3 | 5,764,801 | 1/6 |

In every case the zero return alone forces the predicted bound.
The positive control selects nearest integers relative to the peak.
For sum-normalized nonnegative rows separately enumerate every
sorted feasible code shape over 162 combinations of length, lane
limit and sum limit. Matching sorted coordinates minimizes absolute
error by uncrossing. The input grid has denominator 24 plus exact
equal-tail witnesses. Every tested budget has a matching witness
and every constructed row meets the bound. The grid only checks
these cases. It cannot certify coverage of a continuous simplex.

For n=128 and H=127, use a shared sum of each value column.
With code sum D, compute 128 times the dot product plus (127−D)
times the shared sum. Divide by the constant 128 × 127.
Test 1,032 rows, including equally spaced fractions, approach
to half boundaries, one-hot, uniform and generated inputs.
The two-choice implementation uses just two group counts and
two residue sums to select either floors or nearest integers
before multiplication. It chose floors 576 times. Its largest
certified error approaches 18/127 from below within 0.000001.
The sorted Euclidean projection reaches 16/127. Signed maximizing
columns realize the corresponding error for each tested code.
All 4,128 additional constant or generated column checks agree
exactly with independent centering. Dropping the correction
changes 3,963. The pre-division checks use integer arithmetic.

## Reusing stored activations

The [earlier score study](../2026-12-27-score-phase/README.md)
used reconstructed logits and real values. Here use the original
[stored P and V](../2026-12-04-attention-mass-transfer/README.md)
at two resolutions of one DINOv3 image. At each resolution use
all 288 rows and each consecutive full 128-key panel with nonzero
mass. Keep the final incomplete panel exact. Full panels cover
95.57% and 97.77% of average probability mass. Quantize each
value column per full panel to signed bytes with magnitude at
most 127 using peak scaling. This alone changes the original
output by 0.279% and 0.299% respectively.

The table reports aggregate Frobenius error in percent against
the original normalized probabilities applied to the same
decoded values. Exact block masses are given to all controls.
The JSON also reports combined errors relative to original
values. A local reference to peak P uses coefficient unit P/127.

| Coefficients and correction | 256 | 512 |
|---|---:|---:|
| Static sum 159, capped redistribution | 7.972 | 6.531 |
| Peak threshold, variable sum up to 186 | 0.722 | 0.510 |
| Fixed 1/127, sorted projection and shared sum | 0.869 | 0.599 |
| Fixed 1/127, two choices and shared sum | 0.852 | 0.556 |
| Peak unit enlarged to at least 1/194, two choices and sum | 0.560 | 0.355 |
| Peak unit, nearest with no correction | 0.261 | 0.310 |
| Peak unit, nearest divided by the code sum | 0.326 | 0.392 |
| Peak unit, nearest and shared sum | 0.190 | 0.155 |
| Peak unit, two choices and shared sum | 0.192 | 0.156 |

At a fixed total of 159, concentrated rows are forced to allocate
at least 32 units away from a single peak. The fixed control
uses capped floors followed by largest-remainder increments.
Its uniform guarantee does not optimize the error of this input.
The flexible peak control and two-choice control at the peak
unit use the same coefficient width as the narrow controls.

## Width and deployment limits

A sum of nonnegative codes at most 258 is sufficient for signed
16-bit partials for every value column. For the guarded option
the ideal sum is at most 194 and rounding adds at most 64.
All narrow paths met this condition. The peak-nearest path
exceeded 258 on 447/551 and 1,852/2,124 positive-mass panels.
In natural key order at least one signed partial actually
overflowed on 285 and 1,529 panels respectively. A shared
sum applied **after** the dot product does not prevent these
overflows. The control used wide arithmetic throughout.

These are operator errors and word bounds. No application
threshold, timing or net energy benefit is assumed. The controls
do not charge generation of probabilities, exact alignment,
sum delivery or the final division. Reopen width selection only
if a different representation or resource argument protects
the useful peak path. A better scalar guarantee alone is
insufficient.

## Replay

From the repository root use Python 3.12.16 and the pinned NumPy
in requirements.txt. Run `python -B scripts/shared_value_replay.py`
with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Compare exact
integer checks and use floating tolerances for the development
archive. The two snapshots are reused evidence, not independent
images.
