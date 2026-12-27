# More admissible points than products, still too little span

[Fixed test](https://github.com/Vokerlee/tensor-inference-experiments/blob/1fe6bf65fc6566b8b80bdb8c794dfb388cc6abcd/data/dense-operands-20261227/README.md) ·
[Certificate](../../../scripts/dense_operand_certificate.py) ·
[Cohorts](../../../scripts/verify_dense_operands.py) ·
[Independent algebra check](../../../scripts/audit_dense_witnesses.py) ·
[Points, minors and vanishing polynomials](dense-operands.json)

The [paired execution](../2026-12-27-paired-spatial/README.md)
costs two issues per spatial output in steady state under its
specified ports. Larger dense windows can use fewer ordinary
issues over the reals. We allowed the compiler to specialize
the transform to the entire trained layer and tested all
minimal real transforms of the class below. The same five
SDXL layers serve as development evidence. Five SD 1.5
layers have distinct quantized weight hashes and form a
weight transfer test in the same decoder architecture.

## Operator and exclusion

A single 3 × 3 spatial transform uses one common linear map
from the activation patch to N = (h+2)(w+2) evaluation
coordinates for h × w outputs. The same map acts separately
on each input channel. Each coordinate returns one channel
dot per output channel and contributes along a fixed spatial
direction. Arbitrary scalar gains and exact reconstruction
are allowed but both operands must fit symmetric signed bytes.
Every bounded spatial patch must work. The activation map
therefore has integer columns by testing the unit patches.

- At one input channel the output filters span all nine taps.
  This makes the common map invertible. Applying its rational
  inverse to a unit coordinate gives a patch whose overlapping
  3 × 3 windows are proportional. Their shift identities force
  geometric progressions along both axes, including endpoints.
  Consequently all coordinate patches must be independent
  rational evaluation columns.
- For a primitive homogeneous point (b,a), the length-three
  column is (b²,ba,a²). Form the nine-vector v by taking the
  product of the two axes. For one output flatten its 128
  kernels into a 128 × 9 matrix G. An exact dot must encode
  Gv up to scale. Divide by the common divisor, treating an
  all-zero vector as free. Test against the 127 limit.
- Each layer has a G with full minors of gcd one. The adjugate
  identity on these minors implies that primitive v gives
  primitive Gv. For this output an exact left inverse L gives
  max|v| ≤ 127 times its maximum absolute row sum. The square
  root bounds the product of the two point heights. This
  reduces the unbounded search to the reported finite list.
- Build the evaluation matrix on all survivors. The columns
  correspond to monomials of bidegree (h+1,w+1). A nonzero
  polynomial vanishing at every point certifies deficient
  rank. Multiplication by a monomial gives a witness for
  every larger rectangle. The five minimal rectangles below
  exactly cover (h−2)(w−2) > 8, the strict ordinary issue
  advantage region. The calculation relaxes activation
  magnitude after establishing rationality.

## Exact results

Ranks in each row correspond to output shapes in the table
heading. Required ranks are **65, 54, 49, 54, 65**.
D is the activation peak with weight peak seven. S is the
worst absolute second row value after the first horizontal
division. The layer key gives residual unit and convolution
in decoder.up_blocks.3.resnets.

| Weights | Layer | D | S | Rays | 3×11 | 4×7 | 5×5 | 7×4 | 11×3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL | 0.2 | 13 | 23478 | 77 | 45 | 41 | 38 | 40 | 44 |
| SDXL | 1.1 | 15 | 26490 | 75 | 44 | 40 | 38 | 40 | 44 |
| SDXL | 1.2 | 16 | 21568 | 91 | 51 | 45 | 42 | 45 | 49 |
| SDXL | 2.1 | 16 | 27680 | 84 | 46 | 42 | 40 | 42 | 46 |
| SDXL | 2.2 | 14 | 19320 | 71 | 44 | 40 | 38 | 40 | 44 |
| SD 1.5 | 0.2 | 11 | 21406 | 82 | 46 | 42 | 39 | 42 | 47 |
| SD 1.5 | 1.1 | 15 | 25620 | 77 | 46 | 42 | 40 | 41 | 45 |
| SD 1.5 | 1.2 | 14 | 25676 | 80 | 44 | 40 | 38 | 41 | 45 |
| SD 1.5 | 2.1 | 15 | 25590 | 77 | 44 | 40 | 39 | 41 | 45 |
| SD 1.5 | 2.2 | 14 | 24360 | 73 | 44 | 40 | 38 | 40 | 44 |

Every survivor count exceeds even 65. Every rank falls short.
All five shape controls with unrestricted Cartesian nodes
reach full rank. All 16 small transform directions pass.
All S values are below 32768, confirming the common signed
row rule on the transfer weights.

This excludes a strictly cheaper ordinary **minimal**
reblocking at identical codes, including non-Cartesian
point choices. The proof does not cover extra scalar products
packed into one return, unequal transforms by channel, mixed
spatial and channel operations, modular or complex filtering,
changed quantizers or different output requirements. Equality
of issue counts is possible. No frame latency was measured.

## Replay

From the experiment root the standard library suffices for
`python -B scripts/audit_dense_witnesses.py reports/statistics/2026-12-27-dense-operands/dense-operands.json`.
This evaluates each recorded polynomial at every surviving
point, and recomputes rank lower bounds by column elimination
modulo 1009 and 1013. It cannot certify completeness of the
list without the weights.

For the full check run `python -B scripts/verify_dense_operands.py`
using Python 3.12.16 and the NumPy pin from requirements.txt
with one BLAS thread. Compare the JSON exactly. Only the VAE
headers and ten filter ranges are fetched. Raw weights are
discarded. Revisions and digests are recorded. The
[hosted workflow](../../../.github/workflows/dense-operands.yml)
runs both checks. A second serialization gave the identical
objects. No model execution or generated-image evaluation.
