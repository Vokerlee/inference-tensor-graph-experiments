# Select one decoder file without opening the test images

[Earlier replay](../2026-12-27-pbqp-choice/README.md) ·
[How to produce the files](../2026-12-27-pbqp-reader/README.md) ·
[Calibration sources](../2026-12-27-pbqp-domain/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

The eight unlabeled inputs chose **two-position descent fitted on
generator crops**. Its mean image error was 5.55% below the same
method fitted on photographs on 120 new examples. The choice was
unchanged when we removed both exact candidates. The best file on
the test inputs used single-position descent fitted on generator
crops. The selected file's error was 2.81% above that minimum.

## Decision before looking at RGB

The [protocol](https://github.com/Vokerlee/tensor-inference-experiments/blob/7e888c1fc8b99fedf70a0394ae2a7f36c7a42d7f/.github/workflows/pavt-prospective.yml)
fixes the first 128 records of the fifth FLUX.1-schnell
[archive](https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents/tree/faa32d849127af0f93e3bb774be811faaee30687/data)
(train_512-00004). Prepare six TAEF1 files before loading that archive.
Use all three solvers on each of two batches of eight decoder inputs.
The first comes from encoding the original OpenCV photos. The second
contains the central crops of the generator pilot inputs. Every file
uses the same 524,108 bytes, codebook, activation rule and reader.

1. For selection, the program passes only the latent column at
   zero-based indices 0 through 7 to the readers. Compare each clipped
   output with the original FP32 decoder on those same latents.
2. Select the least mean squared difference across all eight inputs.
   Also record the winner with the two exact files excluded. Break
   ties by file order. A fresh command-line process must reproduce all
   48 per-image deviations and the selected digest. Save both choices
   before decoding any reference RGB data.
3. Measure image MSE against the published RGB targets for indices
   8 through 127. The 120 test inputs are distinct from the eight
   selection inputs. All 128 identifiers and both hash lists were
   checked for internal duplicates and overlap with the four earlier
   archives of 250 records. All checks passed. The other 122 items
   in this archive were not scored.

## File selection and audit

Both error columns use units of one millionth. The first uses eight
FP32 decoder outputs, the second uses 120 different published images.
Fitting times include one export per method and are descriptive.

| Calibration | Search | Fit, s | Selection error | Test error |
|---|---|---:|---:|---:|
| Photos | Single | 23.715 | 1080.56 | 1516.26 |
| Photos | Pair | 24.002 | 1035.19 | 1423.28 |
| Photos | Exact | 26.378 | 1007.29 | 1392.66 |
| Generator | Single | 23.964 | 939.22 | 1307.49 |
| Generator | Pair | 23.702 | **913.42** | 1344.28 |
| Generator | Exact | 25.564 | 948.27 | 1336.68 |

One four-thread Xeon 8573C run spent 23.18 s scoring the six files
and the reference, including initial packing. Scoring in the fresh
process took 24.06 s. These exclude file loading, interpreter
startup and export. The FP32 decoder alone had mean test error
1050.17 in the same units. Every file lost fidelity against FP32.
The selected and best files also had different rankings against
the FP32 output on the test inputs. Mean differences were 1154.00
for pair and 1127.05 for single. A change of validation inputs
therefore matters even if the scoring reference is held fixed.

## Five planned contrasts

A positive gain means lower image MSE for the selected file. Form
one minus the ratio of means. Use the same image indices for both
files in 20,000 paired bootstrap resamples (seed 59123). Report
99% percentile intervals for the five planned contrasts. They describe
uncertainty over the test images conditional on this selection and fit.
If two rules pick the same file the contrast is exactly zero and all
120 observations tie. A repeated comparator supplies no new evidence.

| Comparator | Gain | 99% interval | Wins | Losses |
|---|---:|---:|---:|---:|
| Winner with local methods only | 0.00% | 0.00 to 0.00% | 0 | 0 |
| Photos, pair | 5.55% | 1.44 to 10.28% | 91 | 29 |
| Generator, pair | 0.00% | 0.00 to 0.00% | 0 | 0 |
| Generator, exact | −0.57% | −3.60 to 1.73% | 67 | 53 |
| Generator, single | −2.81% | −6.95 to 0.45% | 50 | 70 |

This is evidence for choosing representative calibration inputs
on this task. It supplies **no image benefit from adding exact
candidates** to the four local files. The extra fits cost time.
A builder concerned only with this deployment would have obtained
the same file from the smaller list. Exact minimization remains a
different requirement when optimizing the specified channel costs.
The comparison with generator single does not rule out equal mean
error. The distribution of other generators or calibration draws
was not tested.

## Reproduce

From the experiment root, follow the [build and fitting instructions](../2026-12-27-pbqp-reader/README.md).
Provide eight unused inputs of shape (8,16,64,64) in a single FP16 or
FP32 NumPy array. Provide the original decoder checkpoint and architecture
in `decoder/`. Give the file paths in the desired tie-breaking order.

```bash
python -B scripts/pbqp_select_preview.py --inputs decoder --model taef1 \
    --latents validation.npy --native-library ./packet.so --threads 4 \
    photos/descent.bin photos/pairs.bin photos/guided4.bin \
    latents/descent.bin latents/pairs.bin latents/guided4.bin
```

The `picked` field identifies the file to pass to `pbqp_preview.py preview`.
The FP32 model and the other candidates are needed only at selection.
To repeat this specific test including generation of the six candidates
use the linked workflow. The repository stores results and file digests,
not third-party weights.

[Selector](../../../scripts/pbqp_select_preview.py) ·
[Protocol](../../../scripts/pbqp_prospective.py) · [Fits](fits.json) ·
[Inputs](inputs.json) · [Decision](picked.json) · [Test](test.json) ·
[Contrasts](effects.json) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52165293813).
