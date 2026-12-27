# Four shared bits recover the signed spatial answer

[Fixed test](https://github.com/Vokerlee/tensor-inference-experiments/blob/34e2cc4d9044a9d92b9a334d1ef9e432569c6252/data/winograd-carry-20261227/README.md) ·
[Binary arithmetic](../../../scripts/binary_winograd.py) ·
[Spatial checks](../../../scripts/verify_winograd_return.py) ·
[Trained screen](../../../scripts/trained_spatial_precision.py) ·
[All choices and probes](winograd-carry.json) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52052779346)

**Decision.** Carry-aware binary transmission removes a real
return restriction in all five layers. At the same four-bit
weights it matches direct integer convolution's activation
range. A single odd modulus ties. When free to redesign
precision, direct convolution has the smallest worst error
on every layer. Retain the joint return as an exact execution
option for an already chosen integer operator.

## Integer checks

The [earlier residue study](../2026-12-09-residue-winograd-range/README.md)
compares residue counts. Here the denominator of the endpoint-factored
F(2,3) inverse is four. With 16-bit binary words, retain two bits
of the common high contribution and one bit for each of the row
and column differences. The [encoder](../../../scripts/binary_winograd.py)
supports a signed 15-bit corner route and an edge parity route.
For the latter, emit interior coordinates first, then the
non-interior pairs on row 0, column 0, row 3 and column 3.
Repurpose bit zero of the second word of each pair. The first word gives its
original parity. One more field bit becomes final after each pair.

Both packets, direct valid cross-correlation and a separate inverse
modulo 65,535 agree on 545 bounded cases. This includes 16 pairs
indistinguishable by one too few low bits at a selected coordinate.
The zero and eight signed interior probes give nine spatial answers
at identical raw low words. All 2,180 individual bit mutations in
the corner record change the answer. A further 256 unrestricted
high-part combinations exercise all 16 records. Those tests are
inverse arithmetic, without a claim about four-bit spatial inputs.
Streaming wrap updates were checked separately on the witnesses and
16 generated tiles.

## Trained comparison

Use only 2,949,120 parameter bytes plus the header of the
[SDXL VAE](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b/vae).
The [earlier trained test](../2026-12-25-trained-rgb/README.md)
uses the same revision but different parameters. All five
same-width 128-input, 128-output filters in the last three
residual units are included. Row labels below are the residual
unit and convolution number. The JSON gives source digests.
No parameters are stored.

For a signed input magnitude D and integer spatial weights G,
bound each spatial output by D times the sum of absolute taps.
For one transformed coordinate with filter vector w, the exact
peak of its dot product is 4D times the absolute sum of w.
The four activation signs can align with each filter coefficient
independently across channels. Divide any common integer factor
out of w and restore it during decoding. For the corner method
bound the four original corners by 16,383 before packing.
Transformed operands must fit signed magnitudes through 127.
All methods except the explicitly wide control keep the spatial
result within 32,767. The wide control removes accumulator and
result limits but retains the same transformed operands.

### Frozen four-bit weights

At peak weight code seven, the numbers are the largest positive
activation codes guaranteed across the whole layer. The last
column is the largest reduced transformed magnitude reached by
a constructed legal input at the parity limit.

| Unit and convolution | Direct | Independent signed | Corner | Parity or odd | Peak reached |
|---|---:|---:|---:|---:|---:|
| 0.2 | 13 | 3 | 13 | 13 | 122,512 |
| 1.1 | 15 | 5 | 14 | 15 | 95,340 |
| 1.2 | 16 | 4 | 16 | 16 | 123,328 |
| 2.1 | 16 | 5 | 16 | 16 | 89,856 |
| 2.2 | 14 | 3 | 14 | 14 | 124,208 |

During the first screen the range calculation used analytical
conditions. The second run added constructive trained probes
and the streaming parity encoder. The filter choices and bounds
were unchanged. Each probe defeats independently interpreting
the low words as signed products. For example, on unit 0.2
filter 76 the first output changes from 13,754 to −19,014.
Both edge parity and the odd inverse recover the exact output.

### Reoptimizing each path

The reference is the real convolution with stored FP32 weights
on a patch in [−1,1]. For one real tap w and its decoded weight t,
put e = |w−t|. The exact supremum over one input coordinate
is e + max(|t|−e, 0)/(2D). Within each rounding cell the error
is affine. The last boundary has the largest absolute weight
mismatch term, and approaching from either side realizes both
rounding signs. The endpoint gives e. Independent signs allow all
tap errors to reinforce for one output. Sum the scalar errors
and divide by the real filter's absolute weight sum.
Take the worst filter in the layer.

Choose one D per layer and independent peak codes per filter
from 1 through 127 using nearest-even rounding. For each D,
minimize each filter error over its feasible codes, then
minimize the worst result across D. Independent evaluation on
both sides of every rounding boundary for all selected filters
agreed within 1e-12. Entries are percentages of each filter's
full absolute output bound, not error relative to a particular
output. Parentheses give D.

| Unit | Direct | Independent | Corner | Parity or odd | Wide |
|---|---:|---:|---:|---:|---:|
| 0.2 | 13.30 (7) | 39.08 (8) | 35.47 (31) | 35.47 (31) | 35.47 (31) |
| 1.1 | 13.36 (7) | 22.70 (5) | 16.79 (10) | 15.95 (13) | 13.74 (31) |
| 1.2 | 13.35 (8) | 40.81 (9) | 37.98 (31) | 37.98 (31) | 37.98 (31) |
| 2.1 | 13.33 (7) | 22.95 (5) | 16.42 (11) | 16.08 (12) | 13.80 (31) |
| 2.2 | 13.58 (8) | 42.44 (8) | 39.02 (31) | 39.02 (31) | 39.02 (31) |

Independent signed words lose in every comparison with parity.
Widening the accumulator alone does not close the gap to direct
convolution, particularly on the three second convolutions.
The odd and parity screens share the same analytical conditions
by construction. Their independent arithmetic comparisons are
the finite witnesses and trained probes.

## Limits and replay

This is an isolated operator with known input range. It excludes
bias, downstream operations, observed distributions, kernel
latency, packing and delivery costs. It does not evaluate network
quality. A full comparison must also allow another transform,
earlier fusion and adequate independent width. Reopen deployment
only if these controls and interface service permit a benefit.

Run `python -B scripts/trained_spatial_precision.py` from the
repository root with Python 3.12.16 and the pinned NumPy in
requirements.txt, one BLAS thread. The public source must accept
byte ranges. The script refuses full responses. Compare exact
integer probes and source digests and allow 1e-12 on scalar
error envelopes. No model installation is required.
