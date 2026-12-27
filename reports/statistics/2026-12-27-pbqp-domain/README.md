# Does the advantage transfer to the next 250 generator outputs?

[Third shard](../2026-12-27-pbqp-third/README.md) ·
[Stronger local methods](../2026-12-27-pbqp-challengers/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

**No consistent improvement in final images.** On the fourth shard
the exact channel search produced larger mean image error than
two-position descent for both calibration sources. With the original
photo calibration it increased error by 5.50%. With crops from the
generator it increased error by 1.70%. The third-shard advantage is
conditional on the tested files and inputs. Both test records remain
part of the application result.

## Test fixed before loading the fourth shard

Fit TAEF1 in six ways. Keep the 524,108-byte format, scale search,
activation quantization, traversal proposals, number of examples and
decoder input dimensions fixed. Start from the eight standard OpenCV
photographs cropped to 128 × 128 and encoded with the original encoder,
or from the center 16 × 16 of each of the eight pilot generator latents
in shard zero (spatial indices 24 through 39). Both calibration tensors
have shape 8 × 16 × 16 × 16. The pilot examples were previously used
to establish the raw input convention. No labels or published RGB
targets were used to fit the six files.

Within each calibration source, the methods start from the same
network. Each makes decisions along its own forward trajectory.
Descent uses all nine starts. Pair search continues each start to
a minimum over every pair of positions. Exact recombination minimizes
the local integer objective. Save and reload all six files before
evaluating the full
[fourth shard](https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents/tree/faa32d849127af0f93e3bb774be811faaee30687/data)
(train_512-00003). All 250 IDs, latent hashes and image hashes were
distinct and disjoint from all 750 preceding records. The native
reader uses oneDNN and four AMD EPYC 9V45 threads. A separate
[CLI test](../2026-12-27-pbqp-parallel/taef1/cli.json) produced the
same exact photo-calibrated file digest.

## Four planned comparisons

Gain is one minus exact mean MSE divided by the control mean MSE,
against the published images. Positive favors exact selection. Wins
are strict improvements by exact selection. The same image indices
are drawn for every file. Report 98.75% paired percentile intervals
over 20,000 draws with seed 95213 (Bonferroni for four contrasts).
Intervals condition on the files.

| Calibration | Control | Gain | Interval | Wins / losses | Sum saved | Sum lost |
|---|---|---:|---:|---:|---:|---:|
| Photos | Single position | −1.00% | −2.59 to 0.49% | 120 / 130 | 0.010792 | 0.014500 |
| Photos | Two positions | −5.50% | −7.63 to −3.72% | 64 / 186 | 0.003658 | 0.023151 |
| Generator | Single position | −2.22% | −3.86 to −0.37% | 111 / 139 | 0.008345 | 0.015612 |
| Generator | Two positions | −1.70% | −2.93 to −0.21% | 100 / 150 | 0.006720 | 0.012291 |

Sum saved and lost add absolute per-image MSE differences in the
favorable and unfavorable directions separately, in original units.

| Calibration | Policy | Image MSE × 10⁶ | FP32 MSE × 10⁶ | SSIM | Decode, ms |
|---|---|---:|---:|---:|---:|
| None | FP32 | 1045.2 | 0 | .92164 | 378.17 |
| Photos | Single position | 1479.9 | 1282.0 | .88474 | 204.93 |
| Photos | Two positions | 1416.8 | 1230.2 | .88984 | 205.14 |
| Photos | Exact | 1494.8 | 1314.2 | .88369 | 203.75 |
| Generator | Single position | 1307.8 | 1151.6 | .90149 | 203.33 |
| Generator | Two positions | 1314.6 | 1145.6 | .90173 | 203.94 |
| Generator | Exact | 1336.9 | 1196.8 | .90037 | 204.62 |

Times are median resident decoding times after three warm-ups.
Fit counters include diagnostics. They cannot price the three
policies against one another.

## Interpretation

As an additional descriptive comparison, replacing the encoded
photos with generator crops reduced published-image MSE by 11.63%,
7.21% and 10.56% for single-position, two-position and exact fitting,
respectively. This compares only one set of eight inputs per source.
It changes image content, the construction of the latent tensor and
its distribution jointly. It does not isolate a cause or justify
choosing a universal calibration source from this test.

The original third-shard and fourth-shard studies also changed
machines. Even photo-calibrated exact files have different hashes.
A sign change on its own cannot identify whether evaluation images,
fitting arithmetic or other host differences caused the reversal.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52161206664) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/fd53a08fb60c2f875b5d5725a1ee92cc4eccea91/.github/workflows/pavt-domain.yml) ·
[Driver](../../../scripts/pbqp_domain_transfer.py) ·
[Inputs and intersections](inputs.json) · [Fits](fits.json) ·
[Four contrasts](primary.json) · [All image results](test.json).
