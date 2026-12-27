# Sensitivity of the dictionary search to calibration

[Complete second-shard test](../2026-12-27-pbqp-confirmation/README.md) ·
[Two dictionaries](../2026-12-27-pbqp-taps/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Changing calibration photos preserved the advantage over uniform
formats on all eight fits. The average advantage over independent
switches was no longer clear. A steepest single-switch descent gave
lower generated-image MSE than exact joint selection for seven of
the eight fits. This is a separate sensitivity check. It changes
both the calibration pool and the evaluation subset relative to
the 250-image confirmation.

## Design

On one EPYC 9V74, sample eight disjoint sets of eight photographs
from the 200 BSDS500 training images without replacement. Seed
20261227 chooses indices into sorted filenames. All 64 file hashes
are distinct. Refit each of seven TAEF1 rules from the original
decoder for every set. All 56 files were serialized, reloaded,
checked on calibration inputs and expanded exactly into the same
integer kernel. The eight hashes were distinct for every rule.
Each file occupied 524,108 bytes.

Evaluate every file on the same 32 development latents. Take every
other entry of the initial 64-input test on shard zero, starting
at the first entry. This leaves shard one out of the analysis.
Score clipped output against the stored RGB images. The 256
measurements for each rule form an 8 × 32 array. Do not treat
these as 256 independent replicates.

On each of the two scale grids, descent starts from the original
codebook and makes the best strictly improving one-position switch
or reversal until no improvement is possible. Keep the lower-cost
result of the two grids. The implementation uses the same full
cost array as the exact search to evaluate neighbors. It measures
the effect of the decision rule, not the cost of computing only the
visited scores.

## Matched outcomes

Means give equal weight to all fit and image combinations. The
gain is one minus the ratio of the joint mean to the alternative's
mean. A win is a lower mean over the 32 images for one calibration
set. The descriptive 95% intervals independently resample eight
calibration indices and 32 image indices, reusing the resulting
Cartesian product across all methods. There were 10,000 draws with
seed 4171. With only eight disjoint calibration sets these intervals
quantify sensitivity, not a population-wide guarantee.

| Alternative | Image MSE × 10⁶ | Joint gain | Interval | Fits won by joint |
|---|---:|---:|---:|---:|
| Dense three-bit | 2894.4 | 46.68% | 37.20 to 57.78% | 8 |
| Two four-bit slots | 1966.5 | 21.52% | 18.49 to 24.76% | 8 |
| Fixed magnitude limit | 1603.2 | 3.74% | 0.42 to 7.21% | 6 |
| One choice per channel | 1545.4 | 0.14% | −4.32 to 4.62% | 5 |
| Independent switches | 1548.9 | 0.36% | −2.95 to 3.25% | 5 |
| Single-switch descent | 1497.7 | −3.04% | −7.61 to 0.38% | 1 |
| Joint switches | 1543.3 | — | — | — |

## Why the direction can change

Read the layer losses in the descent trajectory. For each of its
8 × 33 layers compare the joint and descent optima on exactly the
same input, two grids and proposed vectors. Joint search lowered
the sum of row losses by more than 10⁻¹² on **264 of 264** such
comparisons. The arithmetic mean of 1 − joint/descent over these
layers was 0.673%. All values are available in the descent records.

The end-to-end evaluation advances the two files independently.
The later layer inputs, downstream fits and measured image target
can all differ from the local reconstruction criterion. Better
local solutions do not imply better generalization. These data
cannot distinguish propagation from calibration shift or nonlinear
effects. Use the exact solution to study the possible reduction in
layer error. Do not promise it wins on images for arbitrary fits.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52151746335) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/8be96363cc93db589a8b324039e74b856a8dde40/.github/workflows/pavt-stability.yml) ·
[Evaluation](../../../scripts/pbqp_stability.py) · [Rule](../../../scripts/pbqp_tap_search.py) ·
[All measurements](stability.json) · [Host](cpu.txt) · [Environment](environment.txt).
