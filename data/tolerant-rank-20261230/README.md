# Fixed check of spatial filter rank with one code of slack

The [exact study](../../reports/statistics/2026-12-27-tied-receiver/README.md)
forces affine equality through reachable ties. Here each clipped
output may differ by one code. Test whether any stationary
replacement still needs the entire nine-dimensional tap space
in at least one input channel. Use the same ten 128-channel
[weight banks and peaks](../../reports/statistics/2026-12-27-dense-operands/README.md).
Both cohorts informed the research. The labels development
and transfer refer to their original roles.

## Prediction and stopping rule

Before computing the certificate, predict at least three of
five layers in each cohort strictly pass the uniform reader
test. Count every layer, including failures. Do not select
reader weights, input ranges, precision or tolerance from
the results. Make one check on the frozen tensors. No inference,
model installation or deployment timing is part of this test.

## Why this test

The integer input box has peak D. Each kernel tap has magnitude
at most seven. Add 256 times the corresponding center sample
and any fixed bias in [−128,128], divide by 256, round to
nearest even and clip to [0,127]. A replacement may change
its bias and use real coefficients but must preserve this
receiver and skip. Setting the matching channel center to
three and its other samples to zero gives a base in [619,917].
This leaves more than 391 preactivation units on both sides.

For every deficient channel c of a replacement, take a unit
infinity-norm null vector q_c. Test one output o at a time,
holding channel o fixed. Sign the other null vectors to add
the reference effects. If D times their sum exceeds
(1 + 1/2) × 256 + 7 = 391, scale to just above that threshold
and compare both signs. The replacement gives identical real
answers. Each point is a convex combination of integer inputs
within seven reference units. Indeed slice the box at one
reference value. Each vertex of this slice has at most one
fractional coordinate. Rounding just this coordinate in both
directions proves the claim. The two sets of reference codes
are separated by more than two codes. Monotonicity then
strictly orders the replacement preactivations, contradicting
the identical convex averages. This proves an upper bound of
391 for every reader.

For input channel c form the 127 by 9 matrix A of reference
taps excluding output c. Define m_c as the minimum of
||Aq||₁ over ||q||∞ = 1. Averaging the reader bounds shows
that the sum of D m_c over deficient channels cannot exceed
128 × 391. If even the lower bounds exceed this budget over
all channels, at least one channel retains full rank. Sorting
these bounds also limits how many channels can lose rank.
A nonpass is inconclusive about rank. A unit tap vector gives
an upper bound that can exclude the uniform certificate itself.

## Fixed computation

On each face q_j = 1 any vector v with entries in [−1,1]
certifies m on that face by (Aᵀv)_j minus the absolute sum
of its other components. Symmetry covers q_j = −1. Seek
dual vectors with 24 iteratively reweighted least-squares
steps, starting from the unit vector and smoothing absolute
values by 1/32. Keep the highest verified lower bound per
face including zero. Round dual entries to multiples of
1/65536 and verify the box and every inequality by integer
arithmetic. The worst face certifies the channel. The search
need not be optimal. Include full, deficient and strongly
coupled synthetic controls with known minima. Check the
reported forced channel count against an independent sorted
prefix calculation.

This is a receiver test for a designed integer graph. It
has no direct implication for the task accuracy of either
decoder. Spatially varying replacements are outside the
subsequent stationary issue argument.
