# Frozen check of a return interface on a shared activation

## Decision and competing explanations

A split array can serve two independent spatial results. Can it also
supply an exact dense query, key and value projection with one
16-bit field from each 128-input half, without an internal adder?
The output consumer receives both fields for one column and forms
the complete integer dot before applying scales and bias. There is
no side information about this row in the static control. A larger
decoder shared by several columns is outside that lower bound.

Use the [TinyViT-11M checkpoint](https://huggingface.co/timm/tiny_vit_11m_224.dist_in22k_ft_in1k/tree/47df2afc2abd1405d5917a6ceabf9b921ca3d5ad)
and [timm 1.0.22](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/models/tiny_vit.py).
This is a new projection family for the test. Its third stage has
six attention blocks using one 256-entry vector per position for
three 256-output projections. Use all six and all positions.
Take the eight fixed sample images in [the runner](../../scripts/tinyvit_return.py).
They are deterministic probes, not a population sample. No result
on these projections was used to set a threshold.

The [mobile scale control](../../reports/statistics/2026-12-26-mobile-scale/README.md)
tested arithmetic before scale selection. Here the scale is already
decided. Both paths use the same integer inputs and weights. Change
all six QKV operations together. Keep the rest of the model in FP32.
Use W4 symmetric signed codes with peak 7 per output and A8 with
peak 127 per token, nearest even. Accumulate in INT32 for the
reference. This is a proposed quantized path, not native execution
of the original checkpoint.

## Predictions before execution

1. At least four of six blocks contain an output column whose exact
   dot cannot fit independent fields on the full A8 domain, even
   allowing any balanced split chosen for that column. Otherwise
   reject this prediction. A successful static permutation would
   weaken the reason to measure activations.
2. With native contiguous halves, their two sums of absolute codes
   alone will certify at least 90% of all row and panel pairs for
   one issue. Record the worst image and block as well. If the
   squared norm helps substantially, the cheap observation loses
   part of its appeal. Oracle counts use the computed partials.
3. The absolute-sum policy with exact two-issue fallback must use
   fewer issues over the trace than even the fractional lower
   bound for the static one-or-two-pass class below. Report a miss
   as a miss, including the case of good coverage but insufficient
   benefit. A mandatory full-sum path always uses one issue. The
   proposal cannot beat its arithmetic count.
4. Any difference in a guarded integer answer or the final logits
   against the matched quantized reference invalidates the run.
   Also report changes against the unmodified checkpoint separately.

## Static exclusions

For a bank normalize the absolute nonzero weights by their gcd.
Let L be their sum after normalization. An empty bank has L=0.
One field is sufficient iff L ≤ 258 for these weights. The upper
bound follows by sending the normalized signed sum. For necessity,
translate the inputs to 0 through 254 and let h ≤ 7 be the largest
normalized coefficient. Reserve one h coordinate and six increments
of one coordinate of each other distinct positive magnitude.
The latter increments have total weight at most 126. Every residue
modulo h occurs using at most h−1 increments, since positive paths
in the cyclic group reach every residue and a shortest path has
no repeated vertex. The offset is at most 42. The reserved h
coordinate then fills the interval from 42 through 254h. Add all
unreserved increments, each of size at most seven. Their translated
intervals overlap. This gives at least 254L+1−168 distinct sums,
more than 65536 when L ≥ 259. The other bank can always be fixed
with an endpoint present, as required by row-wise peak scaling.

For a column of unnormalized mass above 516 containing a unit,
some bank has to use a divisor 2, 3, 5 or 7. The other bank
must take every nonmultiple and has gcd one. If even the lightest
such balanced complement exceeds 258 for every divisor, no
partition works. This is a sufficient exclusion. Retain the
inconclusive cases. If U columns in the block fail this test,
even perfect packing of extra column passes needs at least
6 + U/128 issues per row on average. This grants different
permutations per column, no control charge and free tiling.
The compared class computes each full dot in one pass on the
given codes or pays at least one further column pass, without
cross-column sharing. No lower bound is claimed for arbitrary
hardware, an alternative quantizer or processing multiple columns
jointly. Record also a feasible static native layout, and test
a fixed shared reordering per block.

## Dynamic construction and cost

Given the sum S of absolute input codes in a bank, sort each
column's absolute weights offline. The worst magnitude fills
the largest floor(S/127) coefficients with 127 and the next
with the remainder. This follows by moving mass to a larger
coefficient until saturated. Compile the largest safe S for
each bank and take the minimum over the panel. Compare at run
time with two 14-bit sums computed while producing the codes.
Use native output order and six N128 panels of interleaved QKV.
If either bank fails, split each signed input into a low digit
in 0 through 15 and a high digit in −8 through 7. Return both
passes. Even 128 × 15 × 7 fits a signed 16-bit field. Recombine
with the factor 16 in the decoder. Never use measured partial
sums to choose the fast path.

Charge one additional 256-byte issue and 512-byte return per
fallback. A six-bit decision mask per token is sufficient if
each block's weights are known when the activation is coded.
The two absolute sums require reduction hardware, and the fallback
needs digit extraction and an extra decoder update. Exclude an
unpriced timing gain. If the masks cost more service than the
saved issues, retain the static implementation. A direct merged
sum and a wider return remain separate alternatives.

Bound this study to one hosted CPU job with fixed inputs and
implementation checks. Correct execution faults without revising
hypotheses. Do not select a replacement weight format, layer or
model in response to the outcome.
