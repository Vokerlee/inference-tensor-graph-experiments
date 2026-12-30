# Frozen joint-return test for an RGB projection

Use the [previously pinned SDXL output kernel](../../reports/statistics/2026-12-25-trained-rgb/README.md).
Test one interior convolution window of shape 128 × 3 × 3. Flatten in
the stored input-channel, height, width order. Quantize each of the
three original FP32 weight rows independently to the nearest integer
in units of its maximum absolute value divided by seven, ties to even.
Freeze those codes, with no bias or weight scale in the integer answer.
The inputs range over the operator domain. No image, generated sample,
upstream normalization or activation distribution is assumed.

## Prediction and stopping rule

For the twelve consecutive groups of 96 inputs, use the last coordinate
of each as a positive peak anchor. Group the inputs into six consecutive
packets of 192. A group is eligible if some three free columns have
determinant coprime to 12. Use the first eligible group in each of the
first four eligible packets in stored order, with lexicographically
first triples. In order j = 0, 1, 2, 3 their peaks are 20736 − 12^j.
All remaining peaks are 20736. Each packet then has the same overall
maximum. These are designed continuations of a numerical test.

Predict that the four witnesses exist and the joint count below exceeds
the capacity of three arbitrary signed byte dot results. Record failure
if either test fails. Do not change the weights, grouping, thresholds or
choice of witnesses to rescue the prediction.

Each digit k from 0 to 11 decodes to P(2k−11)/12 for its group peak P.
Require exact recovery of the three scaled sums before any further
rounding. The decoder sees the public peaks and all returned sums. It
gets no other input-dependent information. Allow arbitrary recoding
and changes of weights. The total budget for three results is 4608
signed byte products, allowing six padded beats of 256 per row on
average. The capacity bound is (1 + 32640 × 1536)^3, even if the
three lengths are redistributed. Count the joint answers using
the [matrix criterion](https://github.com/Vokerlee/edge-ai-inference-codesign-phd/blob/196549c3af8e6289dc48e9e4a09d554d299f8b2d/notes/core/joint-returns-for-independently-scaled-matrix-inputs.tex).
The selected groups separate four base-12 digits per output by modular
inversion. In other groups count independent column sets of sizes 0
through 3 with weights 1, 11, 121 and 1331. Multiply by 20736^3.
Audit the independent counts by two different formulas.

## Controls

Verify an exact six-result realization by splitting each peak into
a high and low component at radix 144, sharing the byte input.
Check a three-result approximation rounding the peak to a multiple of
144. Bound the deviation using the weighted sum of absolute scale
changes, separately from quantization error. A common peak over each
192-input packet instead permits three exact results for that new
quantizer. No claim concerns the fewest machine instructions, trained
output error, throughput or energy.
