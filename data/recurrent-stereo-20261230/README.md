# A precision test at an actual recurrent cut

[CPU recipe](../../.github/workflows/recurrent-stereo.yml)
· [checker](../../scripts/recurrent_stereo.py)
· [analytical contract](https://github.com/Vokerlee/edge-ai-inference-codesign-phd/blob/28498e19/notes/core/joint-precision-for-a-recurrent-stereo-update.tex).

## Fixed inputs and output criteria

Use the [public RAFT-Stereo graph](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506)
and the pinned [real-time checkpoint mirror](https://huggingface.co/shriarul5273/RAFT-Stereo/tree/97526bde05a11452d25cce032ccb1ad030bb775e).
Require the exact digest in the recipe and a strict state load. Run CPU FP32,
the ordinary correlation path, two levels, shared backbone, seven iterations
and the slow/fast schedule. No training. Use all six labeled pairs from the
[Middlebury 2005](https://vision.middlebury.edu/stereo/data/scenes2005/)
third-size two-view single-exposure archive. Score the negative horizontal
flow of view 1 on every nonzero disparity, dividing the PNG labels by
three. Report each scene and the equal-scene mean. This is a fixed audit,
not the official benchmark protocol or a test of independence from training.

Change only the precomputed update and candidate contexts. Keep the
reset and all other tensors in FP32. Use the high end of the analytical
example interval, 1/24 of a hidden-state unit, for the maximum absolute
one-step error **at matched inputs**. This criterion does not specify
acceptable disparity. Check each update against the original context
at its own trajectory state (2e−6 floating allowance), then let the
changed state drive the next iteration. The extra audit calls are not
part of the proposed inference path.

## Decision fixed before evaluation

- Expect the exact joint rule to fit fewer bytes than the sum of separate
  branch bounds on both resolutions after metadata and padding. Compare
  the simple chord bound too. Prefer that arithmetic if it matches all
  joint sizes and bounds with the same code. If any certified mode fails
  a matched check, reject the implementation.
- Compare complete predictions to FP32 and to the labels, including mean
  absolute disparity error and fraction over one pixel. Compare a static
  pair chosen with hindsight at each resolution under the joint byte
  budget. Claim a quality advantage over this budget control only if both
  mean absolute drift and mean labeled error decrease. Report exceptions.
  Do not adjust the threshold, inputs or widths after seeing accuracy.
- Retain narrower conclusions if the joint bound only improves a
  certificate. Compare keeping the unprojected context plus recomputation.
  No claim of device time, energy, or guaranteed closed-loop accuracy.

## Representation and alternatives

Group 64 consecutive spatial values of one channel in raster order.
Replicate the last entry for padding. Keep two FP32 endpoints for each
of the two fields. Reconstruct the centre of one of 2^k equal bins.
The shift errors a and b are the update half-bin width and twice the
candidate half-bin width, with FP32 rounding allowance. Enumerate k
and l from 0 to 12, minimizing total width, then the bound, then k.
This deliberately prices storage, not the cost of the exhaustive search.

- **separate** adds 2 tanh(a/4) and 2 tanh(b/4).
- **joint** uses the exact coupled bound in the linked derivation.
- **chord** uses max(a,b)/2 + 5 min(a,b)/54. Split the directional
  derivative into the shared direction of length min(a,b) and the extra
  displacement on one axis. Their bounds are 16/27 and 1/2 per unit.
- **static** selects one jointly certified width pair for the entire
  level and image, using all group ranges. **budget** minimizes the
  largest joint bound with one pair under the joint bytes at the level.
  Both are strong offline controls. Also test fixed 4+4 and 8+8.

Bit-pack and decode the two payloads, charging their exact sizes.
Charge 16 bytes of endpoints per group. Adaptive formats pay another
eight bytes per group for the two widths and alignment. The layout
assumes sequential streaming, with fixed widths in program control.
The checker retains headers in ordinary arrays. Charge the full FP32
reset, one read per use, and one write per cache lifetime. This does
not measure cache misses, header generation or actual memory energy.
