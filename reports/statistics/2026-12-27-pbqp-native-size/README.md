# Decoder files beyond calibration resolution

[Complete files](../2026-12-27-pbqp-packet/README.md) ·
[Bias and shortcut targets](../2026-12-27-pbqp-target/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Choice

Keep the original skip-target fit as the main equal-file comparison.
It lowered source-image MSE against both uniform alphabets on each
decoder at both sizes. Removing the mean error before code selection
looked promising on the first 200 photographs but exposed a large
loss on one native TAEF1 image. Keep the individual files, not just
a win rate. Do not select different weights for individual test images.

## What changed?

The calibration data remain eight OpenCV images center-fitted to
128 × 128. Each hosted job regenerates six files using the same
recipes as the target control. The weights are fixed before scoring.
For each file evaluate all 24 [Kodak photographs](https://r0k.us/graphics/kodak/)
both at the calibration size and at the original 768 × 512 or 512 × 768.
This gives 24 times as many output pixels. Cropping changes field of
view as well as scale, so a change cannot be attributed to resolution
alone. These images were used in earlier work on activation budgets
on different checkpoints. They were not used to fit these weights.
The two views are paired observations, not 48 independent samples.

We load each 524,108-byte file once per job and reuse it for both
views. FP32 encoders and original decoders are shared within each
comparison. Runtime lookup tables and activations do not count toward
file length. Rebuilding on a different CPU can change fitted packet
hashes, so the file identity guarantee applies within each run.
The file records are [TAESD3](taesd3/files.json) and
[TAEF1](taef1/files.json).

## Reconstruction of the photographs

Mean squared error against RGB input after clipping to [0,1], in
millionths. The original FP32 row has no 512 KiB constraint.

| Decoder | Code | Bias rule | [128 × 128](taesd3/cropped.json) | [Native](taesd3/native.json) |
|---|---|---|---:|---:|
| TAESD3 | Original | Original | 2131.80 | 1617.38 |
| | Dense | Fixed | 2530.59 | 2150.46 |
| | Two slots | Fixed | 2170.59 | 1630.77 |
| | Mixed | Fixed | 2054.04 | 1556.22 |
| | Dense | Centered | 2476.00 | 2103.33 |
| | Two slots | Centered | 2035.41 | 1534.42 |
| | Mixed | Centered | 1980.27 | 1500.67 |

| Decoder | Code | Bias rule | [128 × 128](taef1/cropped.json) | [Native](taef1/native.json) |
|---|---|---|---:|---:|
| TAEF1 | Original | Original | 2027.39 | 1519.14 |
| | Dense | Fixed | 3694.11 | 2970.38 |
| | Two slots | Fixed | 3393.24 | 2575.89 |
| | Mixed | Fixed | 2879.12 | 2231.65 |
| | Dense | Centered | 3576.10 | 2933.78 |
| | Two slots | Centered | 3200.68 | 2457.63 |
| | Mixed | Centered | 2779.29 | 2471.72 |

Native-size relative decrease of the fitted mixed format against
the indicated fitted control. Intervals use 5,000 paired resamples
of images and seed 1023. Each row uses the same bias rule for both
formats. Wins count lower mixed MSE on individual images.

| Bias rule | Control | TAESD3 % [95%] | Wins | TAEF1 % [95%] | Wins |
|---|---|---:|---:|---:|---:|
| Fixed | Dense | 27.63 [23.26, 33.24] | 24 | 24.87 [21.56, 29.09] | 24 |
| Fixed | Two slots | 4.57 [2.66, 6.77] | 22 | 13.36 [11.56, 15.24] | 24 |
| Centered | Dense | 28.65 [24.85, 33.42] | 24 | 15.75 [−1.44, 26.72] | 23 |
| Centered | Two slots | 2.20 [0.002, 4.68] | 16 | −0.57 [−23.40, 9.76] | 22 |

The centered TAEF1 comparison with two slots illustrates the difference
between a win count and aggregate error. On image 20 the mixed file
scored 6,867 against 1,643 for the sparse file and 1,610 for the
fixed-bias mixed file. Across all images the decreases against the
centered sparse file summed to 4,922 and the increases to 5,260, in
the same units. No image is excluded. We have not established the
cause of this failure. At fixed bias the mixed file won all 24
TAEF1 images against both compressed controls, but it still had
higher mean source error than the original FP32 network.

## Reproduction and limits

[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/88471eb1ee0f4d378d6834465c81336c5e132d49/.github/workflows/pavt-native-size.yml) ·
[Evaluation](../../../scripts/pbqp_sizes.py) ·
[Input hashes](../2026-12-27-pbqp-kodak/kodak.sha256) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52134785900).

The first run stopped at the C++ wrapper's 512-pixel side limit before
the native comparison completed. The rerun supports dimensions up to
768 and retains the vector divisibility checks. Both jobs used four
PyTorch CPU threads, the same native integer convolution path for all
compressed files and batch one. Each record includes source error,
SSIM to source, deviation from FP32 and per-image arrays in ascending
image order. The sample is small. This experiment evaluates encoded
photographs and makes no claim about generated latents or frame rate.
