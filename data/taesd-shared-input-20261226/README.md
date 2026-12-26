# Does the identity path force storage with one input to the whole block?

## Fixed test before reading the first two filters

Keep the [TAESD decoder and checkpoint revision](../taesd-receiver-20261226/README.md)
and the [same output boundary](../../reports/statistics/2026-12-26-taesd-receiver/README.md).
The third filter, header and module topology are known. The first
two filters of block 18 have not been used for the previous check.
This is a test of a stronger dependency, not an independent model.
Read the header and only the three kernel and bias pairs of block 18
from the same decoder. Check the last pair against the saved digests.

The convolution operand and the skip now come from **one input X**.
A compiler may fuse all operations, choose adaptive visit order and
use arbitrary codes. The input is a 1024 square of 64-channel BF16
sites in [−8, 8]. Zero-pad each 3 by 3 convolution. Use the same
per-filter W8 and window dyadic arithmetic as in the earlier prediction.
Use signed [−7, 7] digits for the first convolution and nonnegative
[0, 15] for the next two. Use the absolute peak in all three.
For filters 0 and 2, the output of the FP32 affine dot is rectified
and rounded to BF16. Filter 4 uses the earlier final rule with X as
the skip, including FP32 addition, ReLU and BF16 delivery. Only the
final block vector is required. There is no independent residual
input. Full model input reachability and image quality remain outside
the claim.

## Separating two obligations

Use a uniform early family with lane zero fixed to 7/4. Each other
lane independently takes all BF16 values strictly between 1/8 and
3/8. The first step is 1/4 and the first digits are 7 and 1 throughout.
Therefore the main branch alone has a common response. At an interior
center count distinct final answers per lane as X varies in this
family. Take one representative per answer, keeping the anchor lane
fixed. Call the product of the counts K. Verify that removing the
skip reduces the number of early output vectors to one.

For each of the twelve axial offsets at distances one through three,
change only that single input site to all +7/4 or all −7/4.
These probes keep the first step unchanged. Require that at least
one of the two probes changes one output lane for **every** early
value of that lane. This suffices for delay of an atomic packet
with a hole at that offset, whatever early values are already known.
Test the full dependency through all three convolutions. Check
the exact BF16 readouts with separate arithmetic implementations.

## Predicted capacity and controls

Predict that the delay tests and product bound exclude **84 KiB**
for one visit even under arbitrary ordering. That budget already
admits the previous full-precision-range single-filter ring. Test
the stronger prediction of exclusion at **128 KiB**, the size of
one raw BF16 input row. Keep both outcomes even if the second fails.

Use the 1018 square of centers at least three sites from the edge.
At the first completion of three interior rows or three columns,
at least 3 × (1018 − 2) visited centers have a hole within three
axial steps. Charge log2 K bits per pending answer on the early
family. Price actual repeated visits separately, including a bound
for first visits in raster order using successive independent
three-row bands and the same early input distribution. No hidden
prepass, readable outputs, auxiliary state or free regeneration.

Compare a program retaining independent rings for skip and input
with a program sharing their storage. Also give an exact addressable
source control, charging the additional reads. Count the simultaneous
buffers, work and line rounding. Use 256-byte lines. Compare capacity
only and do not infer cycle savings. The control removing the skip
changes semantics and is for attribution only.

If a fixed probe, arithmetic check or threshold fails, record the
failure without changing the early family, offsets, probes, weights,
layer, output or target. Distinguish insufficiency of a certificate
from existence of a fitting program.
