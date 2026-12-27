# Frozen compression rules on the complete second FLUX.1 shard

[First 96-input test](../2026-12-27-pbqp-taps/README.md) ·
[Where the extra bits come from](../2026-12-27-pbqp-metadata/README.md) ·
[Photo controls](../2026-12-27-pbqp-portability/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

At **524,108 bytes** the joint choice of dictionary reduced mean
squared error (MSE) against generated reference images by 4.97%
relative to the strongest fixed dictionary and 2.77% relative to
independent switches. The intervals for the gain over per-channel
switching and for both exact capacity comparisons include zero.
Charging interactions improves on simultaneously taking favorable
single changes. Exact optimization does not establish a general
advantage over sequentially recomputing marginal costs.

## What was fixed before measuring?

[The test](https://github.com/Vokerlee/tensor-inference-experiments/blob/1b3741f5ce3cf02ddcb51988b7e01968a1170b1c/scripts/pbqp_confirmation.py)
fixes the first 250 entries after shard zero of the
[public teacher dataset](https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents/tree/faa32d849127af0f93e3bb774be811faaee30687/data).
Use the entire train_512-00001 file with the raw latent convention
from the initial eight pilot examples. No selection by output or
retuning on these records. All 250 IDs, latent hashes and image hashes
were unique and disjoint from all 250 earlier records. This tests
one generator and one decoder.

Fit every file before loading the shard, on the same eight OpenCV
photographs. Decode the stored 16 × 64 × 64 tensors directly to
512 × 512 RGB. Measure clipped RGB error against the published
images and against FP32 TAEF1 separately. For the primary endpoint
use the published image, including any codec artifacts. It is not
a human preference score. Within one example, all plans see the
same latent. Each assignment rule uses its own preceding outputs
during fitting. The dense byte kernel, inputs, execution order
within the decoder and thread count are controlled at evaluation.

## Five planned comparisons

Gain is one minus the ratio of the two sample means. A win is
a strictly smaller per-image MSE. Intervals use 20,000 paired
image bootstrap resamples with seed 24680 and percentiles 0.5
and 99.5. The 99% intervals apply a Bonferroni adjustment for five
comparisons. They describe image sampling conditional on the fitted
files. They do not include calibration or machine variability.

| Choice | Control | Gain | 99% interval | Wins / 250 |
|---|---|---:|---:|---:|
| Joint dictionary | Fixed magnitude budget | 4.97% | 3.37 to 6.61% | 194 |
| Joint dictionary | Independent switches | 2.77% | 0.47 to 5.53% | 148 |
| Joint dictionary | One choice per channel | 1.15% | −0.92 to 3.05% | 152 |
| Joint upgrades | Guarded ranking | 1.20% | −0.96 to 3.68% | 134 |
| Joint upgrades | Sequential greedy | 0.003% | −1.80 to 1.89% | 124 |

Independent switches accept negative unary changes, rescore the
combination and fall back to the starting row if required. The
guarded ranking keeps the best of the additive subset, a permitted
singleton and the unchanged row. Sequential greedy updates all
marginals after every change. The exact allocation used only 1,275
of 3,036 available upgrades. On its trajectory 91 decisions differed
from sequential greedy at identical layer inputs. A difference in
labels is not sufficient evidence for better previews.

## File and output measurements

MSE is multiplied by one million. SSIM uses the published image.
Times are per-image medians on four EPYC 7763 threads after three
warm-ups, with shuffled method order, resident oneDNN weights for
the compressed files and no generator timing. Bytes for FP32 are
raw parameters. For the compressed rows they include all headers,
biases, scale fields and boundary weights, not working memory.

| File | Bytes | Image MSE | FP32 MSE | SSIM | ms |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 4,917,772 | 1068.9 | 0 | .91651 | 859.66 |
| Dense three-bit | 524,108 | 3279.2 | 3336.6 | .84822 | 606.67 |
| Two four-bit slots | 524,108 | 2068.7 | 1985.5 | .84596 | 607.36 |
| Mixed | 524,108 | 1666.6 | 1509.6 | .87008 | 603.56 |
| Magnitude budget | 524,108 | 1603.9 | 1435.0 | .87645 | 608.64 |
| Dictionary by channel | 524,108 | 1542.1 | 1367.4 | .88185 | 605.90 |
| Independent switches | 524,108 | 1567.7 | 1398.9 | .88186 | 606.33 |
| Joint dictionary | 524,108 | 1524.3 | 1342.8 | .88400 | 609.40 |
| Upgrade by weight error | 524,108 | 1653.6 | 1490.6 | .86976 | 607.26 |
| Upgrade by unary cost | 524,108 | 1648.0 | 1487.9 | .87769 | 608.05 |
| Guarded upgrades | 524,108 | 1515.0 | 1341.2 | .88039 | 608.67 |
| Greedy upgrades | 524,108 | 1496.8 | 1316.3 | .88356 | 607.57 |
| Joint upgrades | 524,108 | 1496.8 | 1320.7 | .88469 | 606.42 |
| Dense INT4 per output channel | 642,380 | 1590.5 | 1447.0 | .87637 | 603.65 |
| Dense INT4 per tap | 676,172 | 1394.4 | 1203.3 | .88805 | 607.80 |

## Descriptive controls

The joint dictionary improved on dense and two-slot codes on 244
of 250 images each, with reductions of 53.52% and 26.32% in mean
image MSE. These comparisons change the available vectors as well
as selection. They do not isolate the pair costs. Joint upgrades
improved on unary ranking by 9.18% and on per-channel INT4 by 5.89%
with 18.41% fewer bytes than the latter. Finer INT4 scales gave
a stronger control. With one scale per tap, INT4 had lower error
than every smaller file. Both INT4 controls store every coefficient
as an integer from −8 to 7. Per-tap scales use the aligned grid for
exact expansion, as in the other per-tap files.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52149245831) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/1b3741f5ce3cf02ddcb51988b7e01968a1170b1c/.github/workflows/pavt-confirm.yml) ·
[Records and overlap](inputs.json) · [Fits and hashes](fits.json) ·
[Per-image measurements](test.json) · [Adjusted intervals](primary.json) ·
[CPU](cpu.txt) · [Packages](environment.txt).
