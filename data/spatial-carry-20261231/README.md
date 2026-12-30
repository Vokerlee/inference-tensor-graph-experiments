# Sharing an existing high activation plane across a spatial reduction

[Input and checkpoint](../../scripts/mobile_scale_input.py) ·
[Decision test](../../scripts/verify_spatial_carry.py)

## Predictions fixed before running

Take all 17 spatial depthwise operators of the existing MobileNetV2
checkpoint, with their actual 3 by 3 filters, zero padding, feature
shapes and strides. Check all 4 reductions and all 13 stride-one
controls. Use a single 8-bit unsigned input per layer after ReLU6,
per-channel symmetric signed weights at peak seven, and the exact
signed integer output before any normalization or clipping.

Split a 16-bit return into four bits now and twelve later per output.
No feedback, side channels or uncharged input copy. A second consumer
is assumed to retain the four high input bits. This is an explicit
interface option, not a feature attributed to the deployed model.
No independent late summand is required. The comparison is total
extra state retained at the sender across the map boundary. Count
the first message, existing replay, physical row padding, and
additional matrix work separately.

1. For stride two, fresh entries in a single shared map should rule
   out a zero-state solution even with the high bits available.
   A shifted carry from the low-plane dot should require less
   extra state than the lower bound for **any** implementation
   without replay. Count a second four-bit dot in that program.
   Require this separation on each of the four reductions using
   fixed-width per-channel fields and 256-byte alignment per
   output row. Report failure if any reduction does not separate.
2. In stride one the raw low plane fits in the first message.
   A receiver able to compute the low dot can use no retained
   sender state. Counting windows independently would miss this.
3. Check every signed integer output on the pinned image against
   direct integer correlation. Quantize each layer locally, feeding
   the next layer with the original floating reference. This tests
   execution of the selected operator contract, not model accuracy.
4. Test the contrary ownership case. If the high plane must be
   created solely for this answer, expect keeping a compact
   completed result to beat the proposed split on the reductions.
   No claim about real clock time, silicon energy or network speed.

Report conservative whole-map lower bounds by exact counts on
fresh taps, not products of the counts on overlapping windows.
Separate byte/row allocation from information bounds. Include a
small exhaustive shared-image control and reject carry omission.
