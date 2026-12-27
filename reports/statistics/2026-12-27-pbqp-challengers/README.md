# Which alternatives make exact recombination worthwhile?

[Third-shard test](../2026-12-27-pbqp-third/README.md) ·
[Matched export cost](../2026-12-27-pbqp-repeated/README.md) ·
[Exhaustive verification](../2026-12-27-pbqp-census/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Two-position descent closed much of the quality gap on an AMD
EPYC 7763. The exact file still gave **3.65% lower mean image error**
for an extra **2.80 s** of offline fitting, with the same 524,108 bytes.
On separate refits the gain against one-position descent occurred in
seven of eight cases. Its two-way interval includes zero. A choice
of fitting method cannot guarantee better images for every calibration.

## Challenge the local solver

Start each of the nine complete proposals at its coordinate minimum.
For every pair of sites enumerate all 81 combinations. Include the
current labels, so one-site changes are possible too. Take the strict
improvement giving the lowest cost across all 36 pairs. Repeat until
none improves the row and keep the best of the nine final solutions.
The [kernel](../../../scripts/pbqp_recombine.cpp) subtracts each
pair's current interaction from both local fields before adding the
replacement interaction once.

On the inputs that this method reaches, recompute the exact and
one-position alternatives in a separate untimed pass. For the probe
in each of the 33 layers, substitute each of 36 × 81 pairs directly
in the original tables to verify that no improving pair remains.
Over 2,112 output rows, pair descent beat single changes on 190
rows and exact search beat pair descent on 98. These counts use
identical costs within each row. Neither predicts the number of
improved images.

Refit each method end to end using the original eight photographs.
Perform one warm-up and three timed rounds with order shuffled
by seed 1285. Require the same assignment and output digests for
each method on every round. All single-site and exact digests match
the corresponding five-round EPYC [writer test](../2026-12-27-pbqp-repeated/taef1/export.json).
The previous Xeon quality test produced different files. We reused
all 250 third-shard records in the same order, verifying IDs and
both hashes. These are exploratory comparisons on previously seen
inputs. They do not add another 250 independent examples.

| Rule | Selection, s | Total fit, s | Image MSE × 10⁶ | FP32 MSE × 10⁶ | SSIM | Decode, ms |
|---|---:|---:|---:|---:|---:|---:|
| One position | 0.013 | 29.121 | 1527.7 | 1360.5 | .87807 | 587.64 |
| Two positions | 0.038 | 29.097 | 1421.8 | 1239.2 | .88647 | 586.79 |
| Exact | 2.753 | 31.902 | 1369.9 | 1188.4 | .88993 | 586.01 |
| Original FP32 | — | — | 1036.6 | 0 | .92046 | 844.81 |

Times are medians using four threads. Total fit includes construction
of proposals, search and serialization. Selection includes the bound.
Small differences between the two heuristic fitting times are below
the round-to-round variation. All three execute the same dense integer
convolutions. A better file need not run faster.

| Comparison | Image MSE reduction | Paired 95% interval | Wins / losses | Sum saved | Sum lost |
|---|---:|---:|---:|---:|---:|
| Two vs one | 6.93% | 5.57 to 8.36% | 218 / 32 | 0.030078 | 0.003598 |
| Exact vs one | 10.33% | 8.99 to 11.84% | 239 / 11 | 0.040721 | 0.001268 |
| Exact vs two | 3.65% | 2.64 to 4.77% | 181 / 69 | 0.016732 | 0.003760 |

Sum saved and lost are separate sums of absolute per-image MSE
differences in the favorable and unfavorable directions, in original
units. There were no ties. The intervals use 5,000 paired resamples
of images at seed 1023, conditional on the fitted files. The two
host results differ in both calibration arithmetic and execution, so
they do not identify a causal effect of CPU model.

[Pair run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52158537170) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/8d2b1e615c882302491f8db9e966f52b1c2a9755/.github/workflows/pavt-exchanges.yml) ·
[Driver](../../../scripts/pbqp_exchange_test.py) ·
[Row costs](pairs/costs.json) · [Fits](pairs/fits.json) · [Images](pairs/test.json).

## Which conclusions survive calibration changes?

On one Xeon 8370C, reuse the [dictionary sensitivity design](../2026-12-27-pbqp-stability/README.md).
Draw eight disjoint sets of eight BSDS500 training photographs.
On each set fit all four files and evaluate the same 32 development
latents from the first shard. All eight hashes per rule are distinct.
For each of 10,000 draws resample the eight fitting sets and the 32
images independently with replacement. Keep those same indices for
all rules. Compare means over the Cartesian product. This measures
two sources of sampling variation with only eight independent fits.

| Comparator | Image MSE × 10⁶ | Exact gain | Crossed 95% interval | Exact wins / 8 |
|---|---:|---:|---:|---:|
| One fixed order | 1574.6 | 5.73% | −1.78 to 11.30% | 7 |
| Best complete order per channel | 1498.0 | 0.91% | −2.70 to 3.65% | 6 |
| Nine-start one-position descent | 1519.7 | 2.33% | −0.69 to 5.82% | 7 |
| Exact | 1484.3 | — | — | — |

The exact gain over descent ranged from −2.88% to 4.75% across
calibrations. On the descent inputs it strictly improved 1,854
of 16,896 row costs. This separate experiment omits two-position
descent. It neither evaluates the complete third shard nor establishes
that one writer always improves the final result.

[Calibration run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52158167582) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/b981e993651f4e30ef78231c20edf0429070d1c5/.github/workflows/pavt-orderfits.yml) ·
[Driver](../../../scripts/pbqp_stability.py) ·
[Calibration sets, image errors and row losses](calibration/stability.json).
