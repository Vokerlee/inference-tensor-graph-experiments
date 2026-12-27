# Does exact recombination change the deployed preview?

[Derivation and search](../2026-12-27-pbqp-squares/README.md) ·
[Full fitting times](../2026-12-27-pbqp-repeated/README.md) ·
[Previous shard](../2026-12-27-pbqp-confirmation/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

On 250 previously unused examples, exact selection between the
nine proposed vectors at each position reduced TAEF1 preview MSE
by **6.37% against descent from all nine starts**. It won on 215
images. The file size, codebook, scale rule and decoder execution
were unchanged. The two writers advance their own calibration outputs,
so later tables can differ. This is a comparison of fitting policies.

## What was decided before testing?

The [workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/b22932c44e2ef556c075f06493015387a2aacc6b/.github/workflows/pavt-third.yml)
fixes the full third shard of the
[public teacher dataset](https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents/tree/faa32d849127af0f93e3bb774be811faaee30687/data)
and four contrasts. The [driver](../../../scripts/pbqp_third.py)
wrote every file from the eight OpenCV calibration photographs before
loading any of these 250 records. All IDs, latent hashes and published
image hashes are distinct and disjoint from both previous shards.
As in the previous test, compare clipped RGB to the published image,
including any artifacts. The primary metric does not measure human
preference.

Each of the nine feedback orders proposes a 64-element vector at
each of nine positions in a convolution row. A single order is fixed
in advance. An intact proposal selects the best complete order per
row. Descent starts once from each proposal, improving one position
at a time until no such improvement remains. Exact search completes
this last step by considering combinations with a certified lower
bound. All four policies use the same magnitude budget. The separate
switching control can also use a different codebook.

| Comparison for exact recombination | MSE reduction | Paired interval | Wins / 250 |
|---|---:|---:|---:|
| Fixed order | 8.95% | 7.53 to 10.49% | 232 |
| Best intact proposal | 10.16% | 7.87 to 12.71% | 210 |
| Nine-start descent | 6.37% | 4.74 to 8.14% | 215 |
| Joint codebook switching | 4.83% | 3.51 to 6.19% | 198 |

Compute one minus the ratio of mean MSE values. A win is strictly
lower per-image MSE. Use the same image indices for both methods
and 20,000 bootstrap resamples with seed 43019. Percentiles 0.625
and 99.375 give 98.75% intervals per comparison (Bonferroni for
four comparisons). They condition on these files. Changing photos
or arithmetic during calibration can affect the outcome.

## Complete controls

Multiply both MSE columns by 10⁶. The second refers to the same
latent decoded by FP32 TAEF1. SSIM compares to published RGB. Time
is median per-image execution in milliseconds on four Xeon 6975P-C
threads, shuffled after three warm-ups. It excludes loading, fitting
and generation. The original size counts parameters only.

| File | Bytes | RGB | FP32 | SSIM | ms |
|---|---:|---:|---:|---:|---:|
| FP32 | 4,917,772 | 1036.6 | 0 | .92046 | 426.86 |
| Dense three-bit | 524,108 | 2638.6 | 2669.6 | .85098 | 198.49 |
| Two four-bit slots | 524,108 | 1886.5 | 1796.6 | .85613 | 198.47 |
| Fixed order | 524,108 | 1494.8 | 1329.1 | .88368 | 198.02 |
| Joint switching | 524,108 | 1430.2 | 1235.3 | .88350 | 198.36 |
| Joint upgrades | 524,108 | 1533.1 | 1322.3 | .87974 | 198.22 |
| Best intact proposal | 524,108 | 1515.0 | 1324.5 | .87805 | 198.22 |
| Nine-start descent | 524,108 | 1453.7 | 1259.7 | .88279 | 198.18 |
| Exact recombination | 524,108 | 1361.1 | 1181.7 | .88998 | 198.11 |
| INT4 per channel | 642,380 | 1465.1 | 1338.5 | .88086 | 198.31 |
| INT4 per position | 676,172 | 1229.6 | 990.1 | .89690 | 198.61 |

INT4 per position remained better than every smaller file.
The compact exact file used 18.41% fewer bytes than per-channel
INT4 and gave 7.10% lower mean RGB error here. These are additional
descriptive controls. Storage size excludes working memory after
expanding indices for the native integer kernels.

On the descent trajectory the exact solution strictly improved
218 of 2,112 integer row costs. The sum of the 33 layer means
decreased from 0.525724 to 0.525626 at those same inputs. Its
relative change is much smaller than the final image difference.
The layer sum uses no sensitivity weighting. Differences in later
fitted layers and numerical propagation both remain possible causes.

Every recombination trajectory computed all three choices as a
diagnostic. Do not compare fit clocks from this run. The separate
[matched timing](../2026-12-27-pbqp-repeated/README.md) turns off
the extra searches, on different hosts. Its TAEF1 files have
different hashes. Only within-run results are paired.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52155844805) ·
[Input hashes](inputs.json) · [Fits](fits.json) ·
[Four intervals](primary.json) · [Raw test results](test.json).
