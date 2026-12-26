# Which layout preserves a cheap global context computation?

## Prediction before inspecting coefficients

Use exactly the first GlobalContext module of the first bottleneck
of stage zero in [timm/gcresnet50t.ra2_in1k](https://huggingface.co/timm/gcresnet50t.ra2_in1k/tree/3a3174c6ed09834f7957c1650aa441741bcc845a).
This independent target was selected by its graph. No trained arrays
or safetensors header of this checkpoint have been inspected for this
test. Use the specified checkpoint's model.safetensors, with range
requests for its header and module coefficients only. Require FP32.
The expected prefix is stages.0.0.attn. A change of serialization
name is permitted only with a documented mapping to that same module.
Stop on structural disagreement. Do not select a different layer.

[Architecture configuration](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/byobnet.py#L2127-L2138) ·
[Bottleneck](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/byobnet.py#L423-L509) ·
[Attention selection](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/layers/create_attn.py) ·
[Context](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/layers/global_context.py) ·
[Projection](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/layers/mlp.py#L215-L247) ·
[Normalization](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/layers/norm.py#L113-L135)

## Target and physical cut

Take 4096 tokens of 64 channels at the input of this module.
Compute one score per token, a spatial softmax, the weighted mean of
those same tokens, the eight-row projection, LayerNorm with epsilon
10^-6, ReLU, the projection to 64 and addition to the original token.
Use the checkpoint constants as exact real numbers. Both sites must
return their own portion of this complete output. Give both sites
the coefficients and arbitrary local computation. All variable bits
crossing the cut count, including requests and information in control.
There is no free replica of the other half. The compiler may fuse
everything and communicate interactively.

Compare the first and last 32 channels at every token against two
halves of 2048 complete tokens. The input and result use the same
layout. Account separately for the cost if a layout has to be created
from the other one. This is an operator boundary, with no assertion
that these inputs occur at the output of the trained prefix.

## Smooth prediction

On [0, 2] per entry and at the all-ones interior input, predict:

- On each half of the source, the score row and seven differences
  of the first projection rows against the last have rank eight.
  Each 32-row half of the last projection has column rank eight.
- All LayerNorm gains are nonzero. Its affine outputs are strictly
  away from zero at this point, at least one is positive and some
  active coordinate has nonzero centered input.
- With e equal to the smaller of seven and the number of positive
  coordinates, the leading coefficient of log2(1/error) for the
  channel partition is at least 2 × 4095 + 7 + e, hence at least
  8198. Its constructive upper bound is 8204. For the token
  partition an upper bound is 15. Use uniform absolute error
  on the complete unrounded result. These are high-resolution
  coefficients at fixed dimension.

Use exact rank witnesses and signs. Failure at the specified point
does not authorize a search for a different point. An unobservable
context, insufficient independent variation or a local copy could
invalidate the separation.

## Separate finite prediction

Round only the final result to nearest BF16, ties to even.
Require agreement on a fixed binary family of BF16 input tokens.
On the first 32 channels use 1 plus a token sign times a vector
with entries +1/2, −1/2 alternating, starting positive. On the other
32 use 1 plus an independent sign times half the sign of that
channel's score coefficient (zero coefficient takes positive sign).
The rule is fixed before seeing the weights. All sign combinations
are legal and public coefficient knowledge includes these directions.

Consider two balanced sign strings on 4096 positions. On diagonal
inputs the two strings coincide. Predict that for every even Hamming
distance from 512 to 4096 inclusive, crossing two such diagonal
inputs changes a BF16 result for at least one site compared with
its own diagonal, at the same local input. Both signs occur locally.
Verify separation by enclosures or report inconclusive. Keep a
failure even if a different direction would pass.

If confirmed, at most a radius-511 Hamming ball of diagonal choices
can share one transcript. Expect a lower bound above 1800 bits
per window. When whole tokens are local, exchange three 12-bit
counts per site. Compare the two volume bounds for a batch of
16 independent windows on a 256-byte link. No free packing across
directions. The count method is specific to the four public token
types. Include a direct conversion control. There is no speed,
energy or population-accuracy prediction.
