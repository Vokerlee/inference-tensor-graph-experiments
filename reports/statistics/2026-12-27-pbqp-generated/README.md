# Compact TAEF1 previews from generated FLUX.1 latents

[Forward feedback](../2026-12-27-pbqp-feedback/README.md) ·
[Matched search](../2026-12-27-pbqp-tree/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Which file should a preview reader use?

At a common length of 524,108 bytes, select **mixed block feedback**
on these generated inputs. It had the lowest mean error against the
published image, the closest match to FP32 TAEF1 and the highest
mean structural similarity among the eleven compressed files.
The original FP32 decoder still had lower image error on 63 of 64
inputs. The result supports a compact preview decoder when the
distribution budget matters. It does not show faster denoising,
lower peak memory or better full-size generation.

## Transfer without fitting on generated images

The [TAEF1 model card](https://huggingface.co/madebyollin/taef1)
identifies previewing FLUX.1 generation as an application. Previous
comparisons encoded photographs with the small model's own encoder.
Here the input comes directly from a generator. We use the unpacked
16 × 64 × 64 tensors and corresponding 512 × 512 RGB images in
[AbstractPhil's FLUX.1-schnell teacher dataset](https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents/tree/faa32d849127af0f93e3bb774be811faaee30687).
The images are the dataset's published decodes. They are a reference
for previews, not ground truth photographs. These are stored generator
outputs, not a trajectory of intermediate sampling steps.

Before opening the shard we regenerated every file using only the
eight OpenCV calibration photographs at 128 × 128 and the original
photo encoder. All files use the portable scale limit 63. We use
the same fitting rules as in the paired feedback study. These are
independent exports on another CPU. For instance, the mixed feedback
file hash begins with 405ece9a66 here and 7d0258f98b in that study.
Do not assume bitwise reproducibility of floating-point calibration
across machines. No compressed file was changed between images.

We selected train_512-00000.parquet, the first shard of train_512.
Its 250 rows are in the recorded source order. Column reads cover
only metadata, identifiers, latents and reference images. Eight rows
0–7 establish the numeric convention using only FP32 TAEF1. With
no transformation the mean reference MSE was 0.001120, versus
0.003948 after dividing by 0.3611 and adding 0.1159 and 0.014220
for the inverse transformation. See the [FLUX convention](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/latent_formats.py).
The script requires a separation of at least 10% from the next
choice. We use raw tensors thereafter. Score 64 distinct latents at
evenly spaced indices from 8 to 249 inclusive, flooring each index.
The pilot and evaluation samples are disjoint. The subset is systematic,
not a random sample of prompts. We do not extrapolate to the dataset
as a whole.

## Results

Both errors are mean squared RGB differences × 10^6 after clipping.
Image compares to the supplied RGB image. Deviation compares to FP32
TAEF1 for the same latent. SSIM uses valid 11 × 11 windows with a
Gaussian of standard deviation 1.5 in each color channel. Time is
the median per decoder call in milliseconds, including output clipping
but excluding the load, measurement functions and diffusion.

| File | Selection | Image | Deviation | SSIM | ms |
|---|---|---:|---:|---:|---:|
| Original | FP32 | 950 | 0 | 0.92127 | 735.16 |
| Dense | Scalar feedback | 3009 | 3005 | 0.84437 | 314.74 |
| Dense | Group feedback | 2851 | 2856 | 0.85123 | 314.03 |
| Dense | Six sweeps | 3336 | 3346 | 0.81801 | 314.35 |
| Dense | Feedback and five sweeps | 2779 | 2787 | 0.83861 | 312.27 |
| Two slots | Group feedback | 1968 | 1845 | 0.84912 | 315.20 |
| Two slots | Six sweeps | 2816 | 2754 | 0.81200 | 314.03 |
| Two slots | Feedback and five sweeps | 1895 | 1720 | 0.86258 | 312.39 |
| Mixed | Initial codes | 4586 | 4802 | 0.76270 | 312.51 |
| Mixed | Six sweeps | 2047 | 1999 | 0.84536 | 316.48 |
| Mixed | Group feedback | 1677 | 1483 | 0.87090 | 312.88 |
| Mixed | Feedback and five sweeps | 2563 | 2418 | 0.85806 | 312.52 |

One-time expansion to dense oneDNN byte filters avoids rounding a
second time. All eleven compressed files use the same path. There
is no systematic latency claim between compressed alternatives.
An AMD EPYC 9V74 ran four PyTorch CPU threads at batch one. Each
decoder warmed up on three calls, then received one call per latent
in a shuffled order. Direct float64 checks of every inner convolution
use a pilot latent. The original FP32 parameters have 4,917,772 bytes.
The runtime's expanded weights require additional RAM.

## Isolating the choice

Relative decrease in **image MSE** for mixed group feedback over each
control. Intervals use 5,000 paired resamples of the ratio of sums.
Wins count strictly lower errors. The last columns sum reductions
and increases separately in units of 10^-6 across the 64 inputs.

| Control | Reduction, % [95% interval] | Wins | Saved | Lost |
|---|---:|---:|---:|---:|
| Dense group feedback | 41.20 [32.62, 49.47] | 63 | 76,725 | 1,552 |
| Two-slot group feedback | 14.78 [10.31, 18.61] | 57 | 21,004 | 2,391 |
| Dense with refinement | 39.66 [29.05, 50.54] | 62 | 71,095 | 553 |
| Two slots with refinement | 11.53 [9.22, 14.29] | 59 | 14,236 | 258 |

With the same mixed format, feedback lowered image MSE by 63.44%
[59.53, 66.73] against the initial codes, and by 18.11% [9.66, 26.34]
against six sweeps starting from them. Additional discrete refinement
after feedback helped the earlier TAEF1 photo test. Here it produced
a large error on row 180 (0.05554), accounting for about a third of
its total image error. We keep that row. The interval for the mixed
feedback gain over this refined variant spans zero [−0.71, 63.51].
The comparison to two-slot refinement is less sensitive to this failure.

## Reproduction

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52138762607) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/ef320c92ad4296b35c7b01d86139df41bea051c5/.github/workflows/pavt-flux.yml) ·
[Reader](../../../scripts/pbqp_flux_columns.py) ·
[Evaluator](../../../scripts/pbqp_generated.py).

[Input hashes](inputs.json) identify every pilot and test item and the
121,285,088 bytes of selected ranges including metadata. The first
attempt rejected a redirect larger than a 48-byte metadata column.
The reader now checks the length of the final response separately.
[Fit records](fits.json) include packet hashes and layer checks.
[Paired scores](test.json) contain all comparisons in sample order.
No reference images, prompt text, weights or embeddings are stored here.
