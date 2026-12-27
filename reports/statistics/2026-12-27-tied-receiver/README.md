# A quantized residual can identify an entire affine row

[Fixed test](https://github.com/Vokerlee/tensor-inference-experiments/blob/653ab4f7c9e3bfe1b06ddd6105972a8f3077f3b1/data/tied-receiver-20261227/README.md) ·
[Implementation](../../../scripts/verify_tied_receiver.py) ·
[Exact checks](tied-receiver.json)

This reuses [ten filter banks](../2026-12-27-dense-operands/README.md)
with a **designed** receiver. The weights come from two decoders.
The graph is a test of a proposed integer block. The test makes
no claim about their original rounding, skips or image quality.

## Final-code contract

Let g be a filter row, j the matching channel at the center,
v = g + 256 e_j and b an integer bias between −128 and 128.
Round (v⋅x + b)/256 to nearest with ties to even, then clip to
[0,127]. Let D be the prior activation peak and d=floor(D/2).
Exclude only coordinate j when counting unit weights U and
absolute sum S. With dU ≥ 7 and dS ≥ 263, the off-j box
of radius d realizes every integer from −263 through 263.
Use the larger coefficients first and close the residue with
the units. These bounds cover all declared biases.

Choose a central patch x with x[j]=1, achieving numerator 384.
A step with entry 1 at j and a small correction on unit taps
changes the numerator by 256. At x and the two neighbors,
ties give codes 2, 0 and 2. A competing affine map with
the same final codes can only increase the middle value and
decrease both side values. The middle is their average.
All three preactivations are therefore pinned exactly.

The same middle constraint at x plus and minus tangent
directions pins the linear part on the remaining subspace.
Unit exchanges, each other coefficient canceled by units
and the center coefficient canceled by the full off-j box
give independent tangent pivots. The step supplies the
last direction. All constructed points fit by the triangle
inequality. This forces equality even for real affine
competitors using the same fixed receiver and skip.

## Checks and boundaries

| Cohort | Certified rows | Minimum dU−7 | Minimum dS−263 |
|---|---:|---:|---:|
| SDXL | 640/640 | 385 | 276 |
| SD 1.5 | 640/640 | 1379 | 1445 |

Every row passed the range condition. Direct construction
at biases −128, 0 and 128 verified the central value,
both neighbors and the center-changing tangent. A shared
unit correction was checked per nonunit coefficient value.
All source and code digests and the earlier dense JSON were
verified. These are analytical domain tests on existing
weights, without a new task cohort.

On the box [−10,10] squared with numerator x + 5y and
denominator four, enumeration found 55 active samples among
441 inputs. Four signed augmented samples sum to zero and
span three dimensions. Scaling the numerator by 1001/1000
changes 29 ties-to-even outputs by one. With half ties
rounded away from zero, the same scaling changes none.
Adding half a numerator unit before scaling also gives no
change with ties to even. Thus the conclusion cannot be
carried over to arbitrary rounding rules or one-code error.

Run `python -B scripts/verify_tied_receiver.py` from the root
using Python 3.12.16 and the NumPy version in requirements.txt.
Compare tied-receiver.json exactly. The [workflow](../../../.github/workflows/tied-receiver.yml)
also regenerates the dense predecessor. The loader fetches
only pinned VAE headers and the ten bounded filter ranges.
