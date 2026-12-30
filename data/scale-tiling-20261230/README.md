# Two reduction chunks and four independently shifted quarters

[Weights, probes and baseline](../../reports/statistics/2026-12-30-value-delivery/README.md)

## Frozen decision

Use both final TinyViT-11M value projections on the same eight unlabelled
images. Keep one stationary input plan across all 448 output channels.
Count chunks of at most 256 signed bytes, one shared post-scale per
partial vector, and exact addition in output order. Each position can
carry a unary transformation of any one activation, including copies.
It may change source by mode. A mode is a four-bit scale mask. The
encoder may use its own code and the mask only. A fixed per-output
scale is common to all chunks and modes.

For each token let M be the peak magnitude of its 448 normalized inputs.
Each consecutive group of 112 uses gain 1 if its peak is at most M/2,
or 2 otherwise. The common step is M/254. Use round-to-nearest-even
signed codes in [-127,127]. A different code in each large group can
fix its peak while any one coordinate varies. Test the arithmetic
contract on the full such domain for each mask, not just sampled codes.

1. Predict both integer value matrices have full column rank, witnessed
   by a nonzero determinant modulo 65521. Expect a pair of observed
   masks differing in exactly one group in each block. Also report
   whether a pair occurs within a single 49-token window. A pair
   with 336 unchanged and 112 changing coordinates requires at least
   448 + min(112, 336 - 256) = 528 positions in two chunks at full
   rank. A fixed common factor per coordinate can be absorbed in
   the target column. Only the relative change matters for this
   lower bound. If a pair is absent, limit the corresponding claim
   to the supported mask domain. A modular rank below 448 alone
   cannot establish rank loss over the reals.
2. Check three ordinary chunks by exhaustive scalar identities on 255
   codes for each mask, and directly on all observed products.
   With one extra gain boundary per chunk, two split chunks fit.
   Do not assume extra reductions, routing or storage are free.
3. Predict a smaller projected squared error for four shifted groups
   than for a single peak step. The device proposal needs a stronger
   result. Compare with all three static pairings into two 224-code
   chunks. Each pair can choose its own absolute maximum step at
   every token. Require strictly smaller projected and logit errors
   than the best pairing under each metric in both blocks to claim
   a downstream advantage over this ordinary option. Retain all
   results in case of failure. Also report four independent peak
   steps as a control with a different scale contract.

Only one block changes per run. Use the same keys, queries, attention
probabilities, quantized value weights, folded projection and biases.
Reference the same integer weights on unrounded inputs for activation
error. Report full-model differences from the original floating model
as a separate comparison. Sum squared errors across all eight probes
before comparing. These are paired numerical checks. They do not measure
classification accuracy, hardware latency or power.
