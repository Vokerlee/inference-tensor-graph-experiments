# Cross-decoder controls with complete INT4 files

[Dictionary switches](../2026-12-27-pbqp-taps/README.md) ·
[Scale reallocation](../2026-12-27-pbqp-metadata/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Decision

Use dictionary switching as the stronger candidate for TAEF1.
For TAESD3, the two-slot file yielded the lowest error against
photographs. Retaining the predictions of the original TAESD3
instead favors the larger INT4 file. Exact bit allocation has
no consistent advantage over recomputing marginal gains. A
minimum of the local objective need not minimize image error.

## What changes in this comparison?

We fit all plans on the same eight OpenCV photos and reuse the
200 BSDS500 test photographs of the [feedback study](../2026-12-27-pbqp-feedback/README.md).
The small encoder supplies the inputs. These are familiar images
and a different task from scoring generated latent tensors.
Each plan uses its own previous outputs during calibration and
the same dense byte convolution implementation for evaluation.
A full reload and a check of the integer grid precede scoring.
TAESD3 ran on EPYC 7763 and TAEF1 on Xeon 6975P-C. Model and CPU
effects are confounded. The two models share a topology.

The additional dense control uses all signed integers from −8 to 7,
one binary16 step per output channel and the same four-coordinate
feedback as the other files. The file has 33 layers of 18,560 bytes
and 29,900 bytes for the header, boundary weights and biases.
This gives 642,380 bytes. The other files use 524,108 bytes each,
18.41% less. The INT4 control shares its scale across nine positions,
so it does not bound the quality attainable with finer scaling.

For each alternative to a low-bit tap, the weight, unary and joint
rules use the candidates in the [allocation study](../2026-12-27-pbqp-metadata/README.md).
Two further methods address interactions without exhaustive optimization.

- Guarded takes the lowest true cost of the additive subset, its
  best single replacement in each affected row and the unchanged row.
  It never increases the count allocated to a row.
- Greedy takes the most negative remaining marginal and adds each
  pair contribution to its neighbor's marginal after a selection.
  It stops at 92 upgrades or when no favorable change remains.

## Complete outputs

Mean squared errors in millionths. Photo uses the source photograph.
FP32 uses the uncompressed reconstruction on the same latent input.
The files are fitted independently for each model.

| Method | TAESD3 photo | TAESD3 FP32 | TAEF1 photo | TAEF1 FP32 |
|---|---:|---:|---:|---:|
| Dense three-bit | 3458.7 | 2065.4 | 4250.5 | 3527.1 |
| Two slots | 2577.3 | 1445.7 | 3714.7 | 3035.2 |
| Mixed | 2627.3 | 870.5 | 3109.4 | 2307.6 |
| Magnitude budget | 2637.5 | 824.2 | 2976.8 | 2154.3 |
| One dictionary per row | 2628.7 | 799.0 | 2970.4 | 2139.0 |
| Separate switches | 2627.7 | 802.8 | 2984.7 | 2163.9 |
| Joint switches | 2627.5 | 799.7 | 2942.2 | 2114.0 |
| Upgrade by weight | 2652.0 | 831.8 | 3071.9 | 2284.3 |
| Upgrade by unary cost | 2625.7 | 882.8 | 3045.4 | 2247.2 |
| Guarded upgrades | 2642.5 | 804.7 | 2969.0 | 2139.1 |
| Greedy upgrades | 2632.8 | 783.7 | 3004.4 | 2179.4 |
| Joint upgrades | 2659.8 | 804.7 | 2999.5 | 2153.3 |
| Dense INT4 per channel | 2739.6 | 723.7 | 3101.0 | 2314.9 |

## Paired differences

Reduction in mean photo error, in percent with paired 95% bootstrap
intervals. Negative values favor the comparator. All gains, losses and
per-image errors are retained in the two raw score files.

| Candidate and comparator | TAESD3 | TAEF1 |
|---|---:|---:|
| Joint switches vs INT4 | 4.09 [3.71, 4.48] | 5.12 [4.58, 5.69] |
| Joint switches vs two slots | −1.95 [−2.88, −0.95] | 20.80 [19.71, 21.94] |
| Joint switches vs magnitude budget | 0.38 [0.02, 0.75] | 1.16 [0.64, 1.69] |
| Joint switches vs separate switches | 0.01 [−0.34, 0.35] | 1.43 [0.83, 2.07] |
| Joint upgrades vs unary upgrades | −1.30 [−1.65, −0.95] | 1.51 [1.10, 1.93] |
| Joint upgrades vs guarded upgrades | −0.65 [−0.96, −0.32] | −1.03 [−1.63, −0.37] |
| Joint upgrades vs greedy upgrades | −1.03 [−1.34, −0.71] | 0.16 [−0.36, 0.70] |

Against INT4, the same joint switches **increase** the deviation from
FP32 by 10.50% on TAESD3 and reduce it 8.68% on TAEF1. The source and
the reference decoder are different targets. A single quality ranking
without specifying the reference would mislead.

On the inputs encountered by the exact allocation plan, summing
changes to the local objective gives −0.70439 vs −0.70109 for
TAESD3 and −0.31326 vs −0.31307 for TAEF1 (exact vs greedy).
Only 319 and 122 of 19,008 tap decisions differ. These sums
describe calibration objectives of different layers and have no
direct interpretation as RGB MSE. They explain why a large,
reliable advantage over greedy cannot be assumed.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52147876931) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/f314f17a4bd32f1ef3e5189f106e9937c192a563/.github/workflows/pavt-portability.yml) ·
[Evaluation](../../../scripts/pbqp_portability.py) · [INT4](../../../scripts/pbqp_int4.py) ·
[TAESD3 fits](taesd3/fits.json) and [scores](taesd3/test.json) ·
[TAEF1 fits](taef1/fits.json) and [scores](taef1/test.json).
