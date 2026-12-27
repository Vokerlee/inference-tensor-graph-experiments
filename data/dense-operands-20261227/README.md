# Can minimal dense filtering bypass the paired execution?

The [paired spatial trace](../../reports/statistics/2026-12-27-paired-spatial/README.md)
prices 8 issues per 2 × 2 tile. Over unrestricted real numbers
a larger transform can use fewer ordinary issues per output.
Test whether this is still possible with signed bytes.

## Competitor and boundary

General dense valid cross-correlation with 3 × 3 filters, C=128
channels, h × w outputs with both dimensions at least two.
One scalar activation form per spatial point applied alike
to each channel, a channel dot and a fixed spatial direction.
The transforms may be non-Cartesian. The same transform is used
for all output channels of the layer, with arbitrary per-plane
and per-output gains. Require exactly (h+2)(w+2) evaluation
points, integer inputs to the multiplier with symmetric peak
127 and exact agreement on all bounded integer patches.
Do not infer a lower bound against all algorithms.

Use the same [quantizer](../winograd-carry-20261227/README.md)
with weight peak seven on all five listed SDXL filters.
Screen a transfer cohort from the pinned
[SD 1.5 revision](../../scripts/sd15_shapes.py) using the same
five names in vae/diffusion_pytorch_model.safetensors.
Only the header and these byte ranges are allowed. Fail closed
on a shape or digest discrepancy. Do not select alternative
filters by the answer. Report duplicated contents separately.

## Test

For each layer verify full tap rank across outputs at a fixed
input. Use integer minors and a left inverse on a trained
filter across inputs to bound the height of every possible
rational evaluation point. Include infinity on either axis.
Permit exact integer reduction by the greatest common divisor
of each transformed output vector. Screen all points within
the certified bound against all outputs. Compute the exact
span of survivors on rectangles (3,11), (4,7), (5,5), (7,4)
and (11,3). Each larger rectangle beating two issues per
spatial output dominates at least one of these shapes.
A rank deficit therefore rules out all such rectangles.
Verify the small 2 × 2 control and the necessary ranks before
screening. A full span is inconclusive, since activation words
could still fail. An inability to certify the enumeration or
rank is also inconclusive.

Predict exclusion on every development layer and on every
distinct transfer layer. The competing explanation is that
actual filters permit extra rational directions, or that the
tap rank is lower. For the transfer cohort also predict a
common signed second row at the largest activation peak up
to 16 compatible with signed spatial sums. Preserve a failed
prediction. Keep operand legality and service separate.
Retain only checksums, small algebraic witnesses and counts.
No model execution or inference quality claim.
