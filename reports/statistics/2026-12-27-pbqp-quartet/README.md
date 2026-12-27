# Which integer choices fit a joint dense and sparse PBQP search?

[Application group](../2026-12-27-pbqp-applications/README.md) ·
[Fixed rounded positions](../2026-12-27-pbqp-joint/README.md) ·
[Integer minimizer](https://github.com/Vokerlee/tensor-inference-engine/tree/5d06289e94d3ea4dcd6ffb49a981e2b71b1a4698/docs/quartet-minimum.md).

**Decision.** At the same serialized size, the mixed 12-bit code
lowers clipped deviation from FP32 against both fully fitted single-family
controls on all 200 test images on each of two checkpoints. This does
not imply lower source reconstruction error by every measure, a smaller
model than all other formats or faster inference.

## Representation

Use one 12-bit index per quartet of consecutive input channels at the
same output and spatial tap. The first 2,401 entries encode all four
values in [−3,3] in lexicographic order. The next 1,350 choose a pair
of positions and two integers in [−7,7]. Zero is representable in a
slot. The encoder chooses the lowest index for duplicate vectors.
The remaining 345 indices are unused. There is no separate mode bit.
A layer that uses both kinds of codes is not a uniform 2:4 layer.
It cannot be treated as a sparse instruction for the entire weight matrix.

Dense W3 uses the full signed alphabet [−4,3] in each position. The
two-slot control encodes just the sparse rows in the same 12-bit words.
Each output and kernel tap shares a single FP16 step over 64 inputs.
The 30 layers together use exactly 449,280 bytes per plan,
including scales, compared with 4,423,680 bytes for the same FP32
weights. A wider dense comparison uses [−7,7] at a nominal four bits
per entry and 587,520 bytes including scales. It is simulated without
packing. All counts concern the selected weights. The program can
generate the alphabet once. Its temporary tables, workspace, bias,
and unmodified layers are outside this serialized size.

## Search

Try the same 32 scales per tap and output for every domain, from
the FP16-rounded peak divided by n/4, n = 6,...,37, floored at 2⁻²⁴.
Initialization minimizes squared weight error over these choices.
The second step holds scales fixed. Let Y contain one row per rounded
patch, c the original layer output without bias, and d the propagated
skip discrepancy at residual sums, zero elsewhere. For each filter row
minimize mean squared error of Yw against c−d. Round the inputs of
the selected layers to eight bits per image, signed at branch entry
and unsigned after rectification. Subsequent layers see the outputs
of the preceding compressed layers. The original weights and inputs
determine c.

For P patches, H = YᵀY/P and b = Yᵀ(c−d)/P, the quadratic score is
wᵀHw − 2bᵀw plus a constant. Each quartet of w is a fixed positive
scale times a vector of integer codes. A PBQP edge is evaluated with
a 4 by 4 block of H. The implementation updates H w − b after each
changed code. For one remaining coordinate the minimizer is clipped
nearest-integer rounding of the quadratic vertex, or an endpoint for
a linear objective. This leaves 343 dense and 90 sparse trials per
mixed update. The guarantee applies to one quartet at a time.

Run up to six alternating forward and backward sweeps, stopping at
an unchanged row sweep. Four OpenMP threads own independent output
rows. Recompute the final cost by direct convolution for every fitted
row and verify nonincrease relative to its initializer at those
same inputs. Pack and decode all three 12-bit streams. Require exact
equality of reconstructed weights before replaying the decoder in
FP32. Save per-layer hashes rather than redistributing model weights.

## Test and development evidence

Use matching pretrained encoders and decoders, eight fixed OpenCV
calibration images and center-fitted 128 by 128 RGB crops. Development
used all 100 BSDS500 validation images on TAESD3. The next comparison
uses the unchanged 32 candidate scales, six-sweep cap and alphabets
on all [200 BSDS500 test files](../2026-12-27-pbqp-prune/test/test.json)
on both TAESD3 and TAEF1. This split was used for earlier readout
pruning controls, not for selecting these quartet values. Both
checkpoints process the same images. Do not pool them as 400 independent
images. The crops are photographs passed through an autoencoder, not
samples from a complete diffusion pipeline.

Development clipped MSE against the FP32 decoder, times 10⁶, was 1167.7
for fitted dense W3, 1566.8 for fitted sparse W4 and 993.2 for the
mixed solver. Fitted dense W4 with a larger payload reached 594.6.

Test MSE against the clipped FP32 decoder, times 10⁶. Initial codes
minimize weight error on the scale grid. Fitted codes use propagated
inputs and the pairwise reconstruction objective. SSIM compares the
fitted result to FP32 using a valid 11 by 11 Gaussian window with
standard deviation 1.5, constants 0.01² and 0.03² and RGB channel mean.

| Checkpoint | Domain | Initial | Fitted | SSIM |
|---|---|---:|---:|---:|
| TAESD3 | Dense W3 | 2338.33 | 1164.21 | 0.91005 |
| | Sparse W4 | 4256.11 | 1570.89 | 0.88133 |
| | Mixed | 1759.37 | 985.04 | 0.92270 |
| | Dense W4, larger | 1027.09 | 586.45 | 0.95244 |
| TAEF1 | Dense W3 | 6245.87 | 3448.36 | 0.75330 |
| | Sparse W4 | 5041.54 | 3458.77 | 0.75691 |
| | Mixed | 3921.71 | 2762.53 | 0.79554 |
| | Dense W4, larger | 3050.53 | 2204.99 | 0.82995 |

Relative decreases use 1 − sum(mixed MSE)/sum(control MSE).
95% percentile intervals use 5,000 paired image resamples. Gain and
loss sum positive and negative changes separately in unscaled MSE.
A negative decrease means that the mixed solver loses.

| Checkpoint | Control | Decrease % [95%] | Wins | Gain | Loss |
|---|---|---:|---:|---:|---:|
| TAESD3 | Fitted W3 | 15.39 [14.81, 16.00] | 200 | .035834 | 0 |
| | Fitted sparse W4 | 37.29 [36.74, 37.87] | 200 | .117170 | 0 |
| | Initial mixed | 44.01 [43.53, 44.51] | 200 | .154867 | 0 |
| | Fitted dense W4 | −67.97 [−69.75, −66.34] | 0 | 0 | .079718 |
| TAEF1 | Fitted W3 | 19.89 [19.14, 20.65] | 200 | .137166 | 0 |
| | Fitted sparse W4 | 20.13 [19.31, 20.97] | 200 | .139249 | 0 |
| | Initial mixed | 29.56 [28.32, 30.80] | 199 | .231969 | .000132 |
| | Fitted dense W4 | −25.29 [−26.62, −24.02] | 0 | 0 | .111507 |

**Reference matters.** Against the source photograph the fitted
TAESD3 mixed and sparse MSEs were 2617.62 and 2601.13 in units of
10⁻⁶. On TAEF1 the order reversed, 3436.26 vs 4061.55. The FP32
decoders themselves gave 2876.64 and 2767.90. A method that modifies
decoder output can partly cancel an existing reconstruction error.
The evidence supports fidelity to the original decoder. It does not
establish a universal improvement in visual quality.

## Verification and replay

The maximum absolute discrepancy between the fitted row objective and
direct double-precision convolution over both models was under 2×10⁻¹².
The mixed solver used 1.018 s and 1.265 s of search in the respective
single test runs. With statistic collection, initialization, process
overhead, packing and row verification inside the fitting function
these sums were 9.64 and 16.10 s. Hosts differ. These observations are
for cost accounting, not throughput comparisons.

- [Validation run 52124863826](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52124863826)
  at `c98c04091b11d855abd55e4705c8d4ab6dacb9e4` · [per-image validation errors](validation/validation.json).
- [Test run 52125441939](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52125441939)
  at `5aa7e205f317d6a7d93acac5f2fc1b387dc4117d` ·
  [TAESD3](taesd3/test.json) · [TAEF1](taef1/test.json). Each directory includes
  the CPU, compiler, packages and per-layer records for all eight plans.
- [Workflow](../../../.github/workflows/pavt-quartet.yml) ·
  [weight codes](../../../scripts/pbqp_quartet_codec.py) ·
  [row solver](../../../scripts/pbqp_quartet.cpp) ·
  [calibration](../../../scripts/pbqp_quartet.py) ·
  [metrics](../../../scripts/pbqp_quartet_quality.py).
