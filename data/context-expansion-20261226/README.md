# Does the next pointwise expansion absorb the context traffic?

## Frozen prediction and scope

Continue the [global context operator](../global-context-cut-20261226/README.md)
through the immediately following pointwise convolution, stopping
at its accumulator before the next normalization. Use exactly
[timm/gcresnet50t.ra2_in1k](https://huggingface.co/timm/gcresnet50t.ra2_in1k/tree/3a3174c6ed09834f7957c1650aa441741bcc845a),
first bottleneck, stage zero. The [order of operations](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/byobnet.py#L423-L509)
and the context weights are already known. The previous range
checks fetched the header and context parameters. They did not
request the expansion coefficients. This test holds out that one
tensor within the same checkpoint. It is not a new model.

Expect stages.0.0.conv3_1x1.conv.weight, FP32, 256 by 64 by 1
by 1. Document a spelling correction only for this identical tensor.
Fail on structural disagreement. Retain the source range digest.
For rows 0 to 127 take columns 32 to 63. For rows 128 to 255 take
columns 0 to 31. Predict column rank 32 over the reals in both
blocks, both for the stored dyadics and after the following W8
conversion. Quantize each output row by dividing by its largest
absolute entry, multiplying by 127 and rounding to nearest, ties
to even. Use zero codes for a zero row. Prove by exact arithmetic.
No permutation, threshold search or replacement tensor.

## Consequences fixed before the check

Inputs are 4096 independent 64-channel positions. Site A owns the
first 32 channels of every position, B the rest. The nonlinear
update is the same at every position. Each site initially knows
the public parameters. No outputs other than the expansion are
required. Charge every input-dependent bit. A transfer carries
256 bytes in one direction, with packing across positions.

For the unrounded real operation on a box with interior, predict
a coefficient between 64 times 4095 and 64 times 4096 for the
total bits divided by log2 of inverse absolute tolerance at high
accuracy. The first 128 output channels are due at A, the rest at B.
One fixed reference position per input array cancels any spatially
constant update in the differences of two projected outputs.

For the finite deployment variant use unsigned a-bit input codes,
a in {4,8}, on a common scale. Add a common signed byte vector
without clipping and require the exact W8 integer dot products.
The direct term alone is the zero-update control. Predict the
same exact minimum total link transfers with or without the update,
512 at A4 and 1024 at A8. The update can be any deterministic
public function of all positions. The upper program exchanges
the inputs and computes the update locally on both sites.

## Placement control

Keep the same input but assign all outputs for the first 2048
positions to A and all other positions to B. Predict at least
256 and 512 transfers respectively by anchoring one position in
each half. For a finite construction use a positive unsigned
16-bit weight per complete input position, a weighted channel
sum and a total weight followed by a fixed deterministic map
to the signed update. Expect at most three additional transfers
above these bounds. Report weight replication separately starting
from W8 row ownership without replicas. Also charge any return
to the original channel layout separately. The two placements
have different output obligations.

The integer reference is an explicit deployment contract, not
an assertion about what the released model executes. Neither a
quality estimate, a downstream clipping guarantee nor a time or
energy prediction is part of the test.
