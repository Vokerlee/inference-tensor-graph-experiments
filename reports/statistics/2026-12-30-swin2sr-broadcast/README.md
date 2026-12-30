# Can two return panels serve every subpixel phase?

[Frozen predictions](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/f8cd61b36217a8f58bc28526f4a09e9c44af4c3f/data/swin2sr-broadcast-20261230/README.md) ·
[Model card](../../../models/swin2sr-classical-x2/README.md) ·
[Certificate](swin2sr-broadcast.json) · [Integer weights](swin2sr-w4.i8) ·
[Hosted CPU run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52709085255)

## Decision

The trained 64→256 convolution before PixelShuffle cannot deliver one
scalar per output channel in a pair of ordinary 128-column issues
on the proposed 256-byte activation path. The result holds for any
partition within that pair and any independent linear spatial bases.
Allowing readers to receive different numbers of scalars over time
leaves the deadline open.

The [staged filtering comparison](../2026-12-30-staged-service/README.md)
fixed intermediate work. The [TinyViT packet control](../2026-12-30-column-packets/README.md)
changed how outputs share a return. Here the control keeps the broadcast
input and changes the assignment of returned scalars. This is a new
checkpoint for that question. The [earlier filter study](../2026-12-27-dense-operands/README.md)
supplies context on operand limits, with different layers and a different
comparison.

## Three predictions

Each slot feeds one byte scalar to all physical lanes. A lane emits
one scalar for one reader. At saturation, each reader gets as many
linearly independent messages as there are output sites. Features can
mix arbitrary sites of a single input channel and have rational values
on unit inputs. The receiver can use a separate linear inverse for
each reader. Preserve the integer convolution on all valid 4×4 outputs
of independent 6×6 blocks with signed input and weight peaks seven.

| Schedule | Necessary slots from the test | Available | Outcome |
|---|---:|---:|---|
| First and second native panels, each issue | 326 and 323 | 256 each | Both excluded |
| Any pair covering every reader exactly once, sum over two issues | 536 | 512 | Excluded |
| Arbitrary reader rates, mean per issue | More than 227, less than 228 for this lower bound | 256 | Inconclusive |

Using only distinct irreducible patterns of bidegree (2,2) gives
315 and 310 in the first control. The complete certificate accounts
for 594 zero filters among the 16,384 channel-reader combinations.
No row of 64 filters is wholly zero. The largest possible absolute
direct sum over all readers is 5,719. A split program can use two
16-bit residues modulo 65,535 and reconstruct using powers of two
as denominators. Two directions of 128 products each per issue
cover the 32-direction filtering construction in 16 issues per
panel per block. This comparison assumes a 512-byte return and
does not price modular reduction, spatial inversion, buffering,
weight changes or a final 64-channel consumer.

## Why the test works

For one channel and issue, form the rational space spanned by the
activation features sampled on single-pixel probes relative to zero.
Its dimension r costs at least r slots. Returning d scalars to a reader
with a nonzero filter requires d independent multiples of that filter
inside the space. The multipliers are the spatial coefficients of
the corresponding dual basis vectors. Polynomial multiplication
adds the tap and spatial indices. This statement remains true for
real output coefficients since both spaces in the intersection
have rational bases.

Intersect the space with the integer lattice before reduction modulo
two. This preserves its dimension. Do the same for each intersection
with a filter product space. Dividing the filter by its coefficient
gcd makes it primitive, so every integral multiple in the rational
product space has integral polynomial quotient. Thus the binary space
has 2^r − 1 nonzero vectors and at least d of them are divisible by
this reader's reduced filter. A nonzero vector spanning several
blocks can be tested using its first nonzero block.

Homogenize the two grid variables separately, so a filter has bidegree
(2,2) and a product has bidegree (5,5), including factors at infinity.
Charge each distinct irreducible factor its total degree, divided
equally among the readers whose reduced filter contains it. A binary
vector pays at most ten units across all such readers. It contains at
most two distinct irreducibles of bidegree (2,2).

For each channel, bound the number M of readers one vector could cover.
Enumerate its possible counts of mixed factors of degrees (1,1), (1,2),
(2,1) and (2,2). Assign each filter containing mixed factors to one
mandatory factor. Sum the largest eligible counts per type, relaxing
the identities of all other factors. For purely univariate products
enumerate possible divisors of the remaining degrees on the two axes.
The maximum combined upper bound is stored as `single_word_cap`.
It ranges from 28 to 74.

For h active messages of total degree charge A in one issue, this gives

```text
h ≤ min(128, M (2^r − 1))
A ≤ min(4h, 10 (2^r − 1)).
```

For native panels use their own distinct factor sets. For any two
issues covering each reader once, add capacities before comparing
with the channel demands. For arbitrary timing, choose nonnegative
rational prices p and q satisfying p h + q A ≤ r at every integer
rank. Summing over the complete schedule uses each reader equally
often. `two_issues` is this channel's charge per spatial position,
and half their sum is the exact rational lower bound per issue.
The checker verifies every price through rank 128.

## Replay

From the repository root in CPython 3.12.16 use the
[workflow](../../../.github/workflows/swin2sr-broadcast.yml) or run

```sh
python -m pip install numpy==2.5.4
python -B scripts/swin2sr_broadcast.py --replay reports/statistics/2026-12-30-swin2sr-broadcast
```

The [runner](../../../scripts/swin2sr_broadcast.py) verifies the code
digest and recomputes the [bounds](../../../scripts/broadcast_width.py).
Omitting the replay argument fetches the header and a single 589,824-byte
tensor and writes the codes and JSON into the current directory. The
artifact `swin2sr-w4.i8` is a modified copy of that layer from the
[Apache-2.0 checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52).
See the [license](../../../LICENSE). The conversion divides each output
row by its absolute maximum divided by seven in FP32, rounds to nearest
even and stores the signed codes as bytes in output-input-row-column order.

This is a full-box operator result. It does not certify image quality,
a deployed quantizer, measured speed or savings after the final layer.
Revisit the third case only with a constraint or proof that couples
the assignments across channels or issues beyond these additive prices.
