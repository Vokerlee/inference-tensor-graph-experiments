# Integer inverse and trained-filter test

Freeze a bounded implementation test and a layer-level comparison.
The input domain is every real activation patch with coordinates
in [−1,1]. The operator is one linear 3 × 3 convolution, before
bias and any residual or nonlinearity. No inference model is run.

## Integer checks

Use endpoint-factored F(2,3) on two axes. Independent direct
cross-correlation, an odd modulus of 65,535 and the joint binary
decoder must agree in the output range. Verify the nine outputs
at identical low words and the signed pairs at the last
insufficient independent widths. Include all sign patterns on
the 2 × 2 inverse directions, ordinary generated tiles, and
a deliberately incomplete high record. Confirm that at least
one observation is lost on deleting each record bit. Failure
invalidates a recommendation even if the layer screen passes.

## Fixed transfer cohort

Use the [pinned SDXL parameter source](../../reports/statistics/2026-12-25-trained-rgb/README.md)
at revision 462165984030d82259a11f4367a4eed129e94a7b.
Read only the VAE header and the 128 × 128 × 3 × 3 filters of
decoder.up_blocks.3.resnets.{0,1,2}.conv2 and
decoder.up_blocks.3.resnets.{1,2}.conv1. This is the complete
set of same-width spatial convolutions in those three residual
blocks. Do not fetch any fallback checkpoint or retain weights.

Use nearest-even signed peak quantization. One common activation
maximum D per layer, all integers 1 through 127. Per output
channel choose the best weight maximum G from 1 through 127
with step peak/G. Transform the same spatial codes exactly.
Allow extraction of a static integer greatest common divisor
per product coordinate and filter, restored before the inverse.
Use signed byte inputs, one 16-bit return per coordinate and
a signed 16-bit final integer spatial result before rescaling.

Compare direct convolution, independent signed transformed
magnitudes, the four-bit corner record, a parity-packed
record and a single odd modulus. Include the best unrestricted
return width for the same signed-byte transform as a control.
For each layer minimize the largest over filters of the worst
absolute error divided by that filter's absolute weight sum.
Compute the exact scalar envelope and confirm it by separate
evaluation at both sides of rounding boundaries. Keep a second
comparison fixed at G=7 to expose the activation-range screen.
A common activation peak is given. Do not infer the distribution
of that peak or quality of the generated image.

## Predictions and stop

- Independent signed transformed words will limit the admissible
  D below the joint path on at least one layer at G=7.
- After giving each filter its own weight cap, a strict reduction
  of the layer worst error will remain on at least one layer.
  The alternative is that ordinary signed products or a different
  weight precision already remove the restriction.
- The parity-packed and odd-modulus controls should tie on
  numerical room. The corner route can lose through its extra
  signed range condition. Direct convolution can win by keeping
  full-width activations.

Retain failures and do not change the cohort. If the joint path
adds no achievable quality relative to ordinary independent words,
close that claim. Even a strict gain is conditional on cost of
preparation, transfer and inverse work. No latency prediction.
