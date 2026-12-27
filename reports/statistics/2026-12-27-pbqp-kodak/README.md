# Decoder outputs at two frozen activation volumes

[PBQP pilots](../2026-12-27-pbqp-applications/README.md) · [Volume solver and plans](../2026-12-27-pbqp-frontier/README.md) · [Block controls](../2026-12-27-pbqp-stages/README.md)

## Result

At two-thirds A4 volume, allowing exchanges between resolutions lowers
mean squared error on both decoders. Independent knapsack choices do
at least as well on average as the exact pairwise choices at both
budgets. The enlargement of the legal domain accounts for the benefit.
Keep the simpler optimizer when only this distortion model is available.

## Test

[Evaluation](../../../scripts/pbqp_kodak.py) · [Environment](../../../.github/workflows/pavt-kodak.yml) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52105614802) · [Host](cpu.txt) · [Input hashes](kodak.sha256) · [TAESD](taesd.json) · [TAESDXL](taesdxl.json)

Use all 24 [Kodak lossless images](https://r0k.us/graphics/kodak/) in
numerical order. Center-fit to 128 × 128 RGB by bicubic resampling.
Run the matching pretrained encoder and decoder in batches of six with
two PyTorch CPU threads. Reuse plans from the all-A8 anchor and the same
eight OpenCV calibration inputs. Never fit a plan on Kodak. Compare the
clipped output with the same decoder in FP32, not with the source image.
Bit widths are simulated at convolution inputs. Weights remain FP32.
The selected budgets 127 and 254 represent one and two thirds of the
activation elements assigned A4, respectively. All other elements receive
A8. Reuse one output for identical masks. The largest-resolution group
has the most elements. At 254 the global optimum chooses all three
inputs there and only eleven of the thirty inputs in total.

| Mean RGB MSE × 10⁶ | TAESD 127 | TAESD 254 | TAESDXL 127 | TAESDXL 254 |
|---|---:|---:|---:|---:|
| First exceptional input throughout | 2471.82 | 710.27 | 3429.87 | 1041.28 |
| Second | 452.81 | 2569.20 | 660.53 | 3598.28 |
| Third | 361.31 | 2558.30 | 551.88 | 3545.29 |
| One or two per block, independent | 367.49 | 710.27 | 524.32 | 1041.28 |
| Fixed fraction per resolution, independent | 315.29 | 710.27 | 479.70 | 1041.28 |
| Fixed fraction per resolution, exact pairwise | 323.00 | 710.27 | 502.85 | 1041.28 |
| Global volume, independent knapsack | 315.29 | 483.70 | 479.70 | 563.38 |
| Global volume, exact pairwise | 323.00 | 484.30 | 502.85 | 593.38 |
| Global volume, descent across tuples | 323.00 | 484.30 | 502.85 | 593.38 |

Exceptional means A4 for 127 and A8 for 254. The fixed-fraction pairwise
control uses floating enumeration. The global control uses rounded site
costs. Compare site lists in the records. At 127 each fixed-fraction
choice coincides with its global counterpart. At 254 the global pairwise
choice beats fixed-fraction pairwise on 23/24 and 24/24 images. Relative
reductions of the means are 31.81% [26.94%, 36.05%] and 43.01%
[38.78%, 46.68%]. Against independent knapsack the same comparison
gives −0.12% [−2.14%, 2.17%] and −5.33% [−8.26%, −2.76%].
The raw records retain improvements, losses and ties by image. Brackets
show paired percentile bootstrap intervals over images with 5,000
resamples. They describe this small sample, without multiplicity adjustment.

For each decoder and budget, choose a plan on calibration data from
the first five controls plus knapsack. Add both pairwise optima and
repeat selection. Both pools return the same choice in all four cases.
Extra access to pairwise plans gave no gain under this selector. A
faster exact optimizer cannot by itself repair a score that ranks these
images poorly. Reopen for a validated interaction model or an application
with measured pairwise costs. No throughput or energy claim follows.
