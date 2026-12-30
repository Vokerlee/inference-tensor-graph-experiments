# Which context needs precision in a recurrent stereo graph?

**Decision.** The joint certificate saves 8.77% of the two encoded
contexts against adding gate bounds separately. With the full-precision
reset included this falls to 2.94% of the retained cache. The test
for a final quality advantage **failed**. A fixed format at or below
the joint budget was closer to FP32 on every scene, despite failing
the local requirement at both resolutions on every scene.

## What changes during inference

[Rules fixed before the run](../../../data/recurrent-stereo-20261230/README.md)
· [input and runtime recipe](../../../.github/workflows/recurrent-stereo.yml)
· [checker and exact formulas](../../../scripts/recurrent_stereo.py).
The [earlier line audit](../2026-12-30-activation-plane-service/README.md)
compared direct rounding to reusing a fine code. Here a different
graph reuses the same context in consecutive GRU updates, against
different convolution outputs. The experiment changes only the
precomputed update and candidate contexts. It keeps all other
arithmetic in FP32, including the reset. The bound is 1/24 of a
state unit at **matched recurrent inputs**, the upper end of a
specified analytical example. It is not a stereo accuracy target.

Each scene uses the same checkpoint and seven flow iterations.
The fine level makes seven recurrent calls and the coarse level
fourteen. For each changed call, a second evaluation with the
original contexts uses the changed trajectory's incoming state
and features. This isolates the local error. Only the changed
state feeds the next call. The extra evaluations are audit work.

## Storage and local error

Bytes are arithmetic means over six scenes, rounded to the nearest
byte. Pair bytes include group headers, actual emitted bit planes
and padding. Total bytes add the unchanged FP32 reset. Read bytes
assume one complete stream per use, excluding the initial write
of the retained bytes. These counts do not model hits in a physical
cache. Failed groups count where the joint range bound exceeds
1/24 over all scenes, with each stored group counted once.
The last column is the largest observed absolute matched-state
error over all updates and all scenes.

| Format | Pair bytes | Total bytes | Read bytes | Failed groups | Max update error |
|---|---:|---:|---:|---:|---:|
| FP32 | 3,604,480 | 5,406,720 | 45,416,448 | 0 | 0 |
| Separate certificates | 910,304 | 2,712,544 | 22,527,036 | 0 | 0.027446 |
| Joint certificate | 830,497 | 2,632,737 | 21,852,171 | 0 | 0.041629 |
| Linear chord | 841,777 | 2,644,017 | 21,947,716 | 0 | 0.039330 |
| Fixed 4+4 | 570,027 | 2,372,267 | 19,965,269 | 36,541 | 0.479321 |
| Fixed 8+8 | 1,026,048 | 2,828,288 | 23,826,432 | 0 | 0.030164 |
| Certified static per level | 976,213 | 2,778,453 | 23,128,747 | 0 | 0.030472 |
| Budget static per level | 799,061 | 2,601,301 | 21,594,795 | 9,226 | 0.159133 |

The joint certificate uses fewer bytes than the separate rule at
both levels of every scene. The smallest savings are 59,856 and
15,424 bytes on the fine and coarse levels respectively. The
linear chord costs only 0.43% more total storage than the exact rule.
It avoids the nonlinear formula, but the checker still enumerates
widths. This is reason to investigate a cheap selector before
implementing precision control. No matched check exceeded its
per-element envelope by the floating allowance of 0.000002.

The fixed controls use the same group endpoints. The two static
policies know all spans in advance. One minimizes width subject to
the joint bound, the other minimizes its worst bound under the joint
byte budget per level. Their widths are program constants per image
and level. The adaptive choices pay an additional 64-bit header per
group. Range collection, header accesses and decisions have not
been timed on an accelerator.

## Final disparity

All labeled third-size pairs from Middlebury 2005, view 1 versus
view 5. Exclude unknown labels. Divide positive labels by three
according to the [data documentation](https://vision.middlebury.edu/stereo/data/scenes2005/).
Average the six scene means equally. MAE compares to ground truth,
bad-one is the percentage with error strictly over one pixel,
and drift compares the final map to the unmodified model at the same
valid pixels. Errors and drift are in pixels.

| Format | MAE | Bad-one (%) | Mean absolute drift |
|---|---:|---:|---:|
| FP32 | 0.906800 | 19.8049 | 0 |
| Separate certificates | 0.906311 | 19.8118 | 0.006618 |
| Joint certificate | 0.905982 | 19.8149 | 0.011490 |
| Linear chord | 0.906080 | 19.8106 | 0.010425 |
| Fixed 4+4 | 0.908396 | 19.8238 | 0.044262 |
| Fixed 8+8 | 0.906707 | 19.8168 | 0.003073 |
| Certified static | 0.906788 | 19.8176 | 0.003406 |
| Budget static | 0.906043 | 19.8042 | 0.008997 |

| Scene | Joint MAE | Budget MAE | Joint drift | Budget drift |
|---|---:|---:|---:|---:|
| Art | 1.34897 | 1.34939 | 0.01688 | 0.01319 |
| Books | 0.88283 | 0.88323 | 0.01105 | 0.00874 |
| Dolls | 0.63368 | 0.63392 | 0.00855 | 0.00731 |
| Laundry | 1.27150 | 1.26955 | 0.01979 | 0.01452 |
| Moebius | 0.65635 | 0.65713 | 0.00631 | 0.00526 |
| Reindeer | 0.64257 | 0.64303 | 0.00637 | 0.00496 |

The labeled mean favours the joint rule by only 0.000061 pixels
over budget static, with a reversal on Laundry. The drift and
bad-one comparisons favour budget static. A uniform local bound
limits the worst update, whereas drift here averages the effects of
repeated use and feedback over many pixels. There is no basis for
claiming a quality improvement or population generalization.

## Alternatives and reproduction

The unprojected FP32 source uses 1,802,240 bytes on average. It
beats every complete cache in capacity but would require repeated
projections or a different schedule. The cached three-way projection
is already present in the upstream code. This audit makes no claim
of acceleration, no benchmark leaderboard submission and no assumption
that the checkpoint has never seen these scenes.

Use [2258e627fe69](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/2258e627fe69d8cd8494fef61d9122faa655db96)
and the linked recipe with assertions enabled. [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52825178203)
· [CPU](cpu.txt) · [packages](environment.txt).
[Raw records](stereo.json), SHA-256
`f9f0d2e6b80df5470a67f25327e1c8c43c8664e66ed75ebcf67ebefd1382f30c`,
include file digests, every scene, shapes, width counts, SHA-256
of the two concatenated payload streams per level, static bounds
and matched checks as pairs of maximum absolute error and maximum
signed excess over the local envelope. The FP32 pair size is two
thirds of the unchanged cache. In the JSON only compressed modes
store the pair size separately. No images or weights are retained.
