# Can a shared U4 line record help on a decoder?

Use the [fixed CPU recipe](../../.github/workflows/activation-plane-service.yml)
and [checker](../../scripts/activation_plane_service.py). Inputs are fetched only on
the runner. Retain their hashes. Neither weights nor images are redistributed.

## Decisions fixed before execution

1. Require both five-bit encodings to reproduce direct nearest-even rounding on
   **every** unfolded input at the requested window scale. Stop on any mismatch.
2. Use eight fixed images per checkpoint to pick the cheaper encoding per
   layer, resolving ties in favour of native U4 plus a flag. Keep this selector
   only if total line bits, with 20 choice bits per image, fall below **both**
   single-format totals on ten other images for each checkpoint. Otherwise
   prefer one format wherever it suffices. Report reads with all planes
   enabled and a zero-skip control separately.
3. Compare mean RGB MSE from the FP32 reconstruction on the same ten
   held-out inputs. Retain the local dyadic advantage over a common image
   scale only if it beats **both** global U4 controls on each checkpoint.
   Test whether just rounding a stored U4 code a second time is competitive.
   Also report per-site U4 (different scales within a dot product), source
   MSE and paired exceptions. A local advantage alone does not establish
   that the fifth bit improves quality. No threshold tuning or follow-up sweep.

## Scope of the accounting

Change inputs to convolutions 2 and 3 of every residual decoder block
after ReLU. Use identical unfolded FP32 products, frozen weights and one
latent per source image. Compare two related checkpoints, TAESD and TAESDXL.
Use one unsigned U4 scale per 3 by 3 window over all channels with a
power-of-two step covering its maximum. The competing global steps cover
one full feature tensor, either dyadic or peak divided by 15.

In raster order the incoming row bypasses the line buffer while the other
two rows are read. Flush with padding. One stored site read serves up to
three horizontal windows. Charge all 64 channels of an enabled plane and
one byte of metadata per site read or write. Assume metadata lookahead
and separate plane enables. Count memory bits, excluding shift registers,
logic, interconnect and arithmetic. These figures cannot by themselves
predict energy, latency or perceptual quality.
