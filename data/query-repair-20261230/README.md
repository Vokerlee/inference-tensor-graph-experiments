# Which part of the attention error is recoverable?

Use the [frozen delivery comparison](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/7762f8a6519e874308d73274a24f4ed78d1044b6/reports/statistics/2026-12-30-value-delivery/README.md)
without changing inputs, blocks, masks, scales, reference, probes or
query and key computation. Use its routed four-bit arm as the failure
to explain. This study has no calibration step. No additional intervention
will be selected after inspecting the output.

## Decision before running

For an error matrix E over query positions the best constant correction
in squared norm is the row mean. Its recoverable energy is the number
of queries times the squared norm of that mean. Measure this share at
the projected reader, separately in both blocks. Predict that a majority
of the squared error in the second block is removable. Half marks a
majority of the **observed** error energy, not an accuracy tolerance.

Predict that the correction using actual score masses beats both
uniform error restoration and centering before quantization on the
second block's projected norm. Report whether it also beats both on
logits in each block. If the share is small, do not claim that a
constant shift repairs the main error. If static centering ties or wins,
do not infer a need for late scores.

## Matched comparisons

1. Reproduce the dense quantized and routed four-bit logits exactly
   using the stored hashes. Validate original scores and activation
   indices. Hold these scores fixed in every intervention.
2. Uniform error restoration applies the dense value matrix once to
   the token mean input, minus the mean sparse values. No score input.
3. For early centering, subtract the mean dense byte vector from each
   token, quantize residuals to a fresh four-bit grid using the window
   maximum, and restore the dense value response of the mean. This
   deliberately allows a different activation range and a second pass.
4. A single shared score profile averages the head profiles. Restore
   the weighted local value error using that common profile.
5. The per-head method projects each input weighted by the head's
   average probability over queries. Subtract the mean sparse head
   output already computed. Compare against direct projection of the
   true error for verification only. No dense token product is used
   to form the candidate.
6. For a finite control quantize each probability row to nonnegative
   integers summing to 255 by largest remainder with token-order ties.
   Only the correction uses these masses. Compute the aggregate in
   integers, verify exact signed-digit reconstruction and compare with
   rounding that aggregate back to one byte before the product.

Use the same learned output projection and run the entire remaining
network in each case. Save squared errors, decision changes, operator
hashes, timing scope and uncorrected controls. One branch at a time,
eight unlabelled probes. No statistical or task-accuracy inference.
