# Score return accuracy and a delayed maximum

Use the [fixed DINOv3 probability/value capture](../../reports/statistics/2026-12-04-attention-mass-transfer/README.md)
at both resolutions. Use every archived head and sampled row from
that capture. One image with two resolutions is one source. No claim
of a held network or downstream task outcome.

## Separate obligations

Check c(g) = round-to-nearest-even of 127 times 2^(-g/8) by integer
comparisons. Expect 40 final symbols, at least 42 with a possible
one-step advance, and 65 with arbitrary advance. Test arbitrary
response windows, actual 128-word layouts with signed 21-bit maxima
and shifts, cross-column packet recovery and corruptions. Check
that a low-dimensional shared-key example with 63 × 64 live tokens
permits suffix probes at a ternary receiver. Compare the streaming
table to direct integer normalization and a rescaled rounded sum.

The archive contains probabilities, not original scores. Use log2
of the positive probabilities with step 1/8 and offsets of zero
and half a step before rounding as two synthetic score rows.
Zero probabilities are excluded from live codes. Do not equate
these with recorded QK. Use consecutive blocks of 128 keys.

## Quality comparisons fixed before replay

Compare each normalized output with the original probabilities
renormalized in float64 times the same archived V. Report the
aggregate relative Frobenius error over all outputs at each
resolution, per-row absolute error norms and discarded probability
mass. Keep the two resolutions and the two offsets separate.
Measure the grid alone, final-maximum integer rounding alone
on exact probabilities, the combined target, and tile-local
integer rounding with exact exponential rescaling. Include the
same five-row payload decoded to a floating exponential on the
locally retained gaps. The latter requires a different value path.
Also test eight-bit unsigned integer rounding on exact probabilities
as a stronger width control.

Prediction: in all four cohorts the additional output perturbation
from coefficient rounding on the score grid is larger in Frobenius
norm than the perturbation from the grid itself. The floating
decoder of the same packet should improve on the integer target
at both resolutions on the zero-offset construction. Count failures
without changing tolerances. An exact payload for an inferior
target is not a quality result.
