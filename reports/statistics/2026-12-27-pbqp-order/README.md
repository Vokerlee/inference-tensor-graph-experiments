# Which positions need more bits when the traversal changes?

[Motivating observation](../2026-12-27-pbqp-metadata/README.md) ·
[Two model controls](../2026-12-27-pbqp-portability/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

In each of the nine cyclic orders on both models the last position
processed by triangular feedback received the most four-bit upgrades
in aggregate. The peak followed the traversal even when the center
of the kernel came last. A hardware rule reserving extra bits for
one fixed corner would confuse scheduling with spatial role.

| Decoder | All upgrades over nine orders | At the last rank | Share | Last vs mean of other ranks |
|---|---:|---:|---:|---:|
| TAESD3 | 21,016 | 6,216 | 29.58% | 3.36× |
| TAEF1 | 13,000 | 3,309 | 25.45% | 2.73× |

## Intervention

Keep the layer inputs, activation rounding, target, step grid and
within-tap order fixed on the trajectory of the original fitted file.
For each layer rotate the nine 64-entry blocks before triangular
factorization. Restore physical order before generating additional
four-bit options. Minimize the same binary quadratic over these
options with at most 92 upgrades. Only the original order advances
the network. At zero rotation the observer checks all anchor weights,
candidate differences and selected bits against that trajectory.

Each physical position occupies each rank once. If a single fixed
spatial corner explained the peak, its location would persist.
The rows below sum decisions across all 33 inner layers, 64 output
channels and nine orders. Ranks run from first to last. Positions
run from upper left to lower right in row-major order.

| Decoder and grouping | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TAESD3 by rank | 1786 | 1469 | 1693 | 1546 | 1619 | 1823 | 2207 | 2657 | 6216 |
| TAESD3 by position | 2481 | 2011 | 3024 | 2116 | 1656 | 2253 | 2386 | 2063 | 3026 |
| TAEF1 by rank | 1441 | 1169 | 1283 | 1072 | 1031 | 1208 | 1114 | 1373 | 3309 |
| TAEF1 by position | 1627 | 1306 | 1640 | 1464 | 924 | 1321 | 1611 | 1294 | 1813 |

The center receives relatively few upgrades after averaging over
rank. Thus spatial structure also matters. Cyclic orders preserve
most adjacencies, so the intervention cannot isolate every order
effect or establish a universal property of convolution.

## Interpretation and limits

Feedback treats the unprocessed suffix as real-valued. It has no
such freedom after the last block. Its remaining desired values may
lie far from the available discrete codes. This explains why order
can affect the benefit of a wider dictionary. There is no general
lower bound on that benefit. For a diagonal Gram matrix each
coordinate is independent and reordering whole taps merely permutes
independent decisions, apart from ties.

The original order minimized the sum of the 33 fixed-input losses
after allocation among these rotations on both models. This is
descriptive only. Summing objectives from different layers does not
give RGB error. No alternative order was selected by scoring final
images. The two jobs fitted independently on EPYC 7763 and 9V74.
The TAEF1 file differs from that on the initial 7763 host.

## Replay data

The two compressed NumPy archives contain one little-endian FP64
array named rows with dimensions 33 × 64 × 54. Each row has nine
unary changes, 36 pair coefficients in strict upper-triangular row
order including both cross terms, and nine chosen zero-or-one flags.
They describe only the original trajectory. The sum of the selected
unary and pair entries is the change relative to that row's starting
loss. The upper bound of 92 is shared by the 64 rows of one layer.
The JSON records include a SHA-256 digest of the uncompressed array
in C order. Neither weights nor activations are stored.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52149027432) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/66e84c6a6393a24c79f5897647acca68dedee22c/.github/workflows/pavt-order.yml) ·
[Observer](../../../scripts/pbqp_tap_order.py) ·
[TAESD3 observations](taesd3/order.json) and [costs](taesd3/objectives.npz) ·
[TAEF1 observations](taef1/order.json) and [costs](taef1/objectives.npz).
