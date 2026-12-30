# Can the 26-issue line program sustain its rate?

## Frozen decision

Reuse the [same two sets of five ranges](../../reports/statistics/2026-12-27-dense-operands/README.md)
and [integer residual](../../reports/statistics/2026-12-27-residual-finish/README.md).
The [previous service model](../../reports/statistics/2026-12-27-paired-spatial/README.md)
uses adjacent short tiles. Here one block supplies 16 outputs from a
complete 6 × 6 patch. Blocks are independent, with duplicated halos.
All weights are ready in their transformed layout in on-die memory.
The two local memories each have a 2 MiB limit. Time begins before
loading the bias and weight panels into local storage and ends at the
last clipped byte. Exclude host transfers and weight transformation.

Try to sustain one block every 26 ticks on 96 groups of 128 blocks.
The fixed input and output comparisons have a symmetric integer input
box, absolute weight limit seven, signed 16-bit direct spatial sums,
a 256-fold skip and signed bias in [−128,128]. Divide by 256, round
to nearest with ties to even and clip to [0,127]. A signed modular
decode must precede the skip. No tolerance or range adjustment.

## Prediction and alternatives

- Expect 3/5 development and 5/5 transfer ranges to fit, determined
  by the already published peaks. No fresh weight prediction is claimed.
  Check the 36 × 9 bilinear basis, a full-width signed stress case,
  an illegal peak-16 input and the complete signed rounding interval.
- The previous 64-byte sink alone requires 32 ticks per block.
  Ping-pong panels also exceed local capacity at 128 blocks per sweep.
  The proposed layout recycles addresses after a read and alternates
  adjacent tile pairs during matrix issue. Predict no stale reads,
  no port collisions and a negative control when the swap is disabled.
- Use five 128-lane input adders and five modular output adders, fixed
  rotations, two modular dot reducers per column, a 128-lane final stage,
  one 256-byte global source and a separate 128-byte sink. Reuse eight
  idle source ticks for the skip. Keep the two 128 × 128 halves, weight
  latency and 256-byte input and 512-byte output of the matrix unchanged.
  Count tag storage, temporary buffers and the cold pipeline.
- The ordinary comparison grants free nonmatrix work. It requires the
  same exact independent real or complex line results in every block
  with a common vertical factorization. Arbitrary joint horizontal
  processing is allowed. At least 27 issues per independent block
  follow from the horizontal projection bound. Require the complete
  cold schedule to beat 27 times the number of blocks. Also report
  the weaker unrestricted 22.5 issues per independent block before
  rounding. Do not claim a lead over unrestricted fusion.

Reject a service claim on any failed equality, storage or port test.
Keep a failure in the comparison. A faster tick rate, trained quality,
the actual prevalence of the workload and a measured hardware advantage
are outside this test. Run once with Python 3.12.16 on hosted CPU via
`python -B scripts/verify_staged_service.py`.
