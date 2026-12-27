# Can an entire decoder weight file fit in 512 KiB?

[Application map](../2026-12-27-pbqp-applications/README.md) ·
[30-filter comparison](../2026-12-27-pbqp-quartet/README.md) ·
[Deployment controls](../2026-12-27-pbqp-runtime/README.md)

## Result and intended use

A distributor can store either TAESD3 or TAEF1 in **524,108 bytes** using
a fixed decoder topology shared by the reader. Both load and execute
in a fresh process before it reads the original checkpoints. The useful
choice is the code for an equal-size file. The mixed code reduces error
against the FP32 decoder and against the source photographs relative
to both uniform formats. With identical CPU byte kernels, changing
the code family has little effect on execution time.

512 KiB is an illustrative storage budget. It is not a measured hardware
limit. There are 180 bytes to spare in a 524,288-byte slot. For a known
reader and fixed layout, the minimum weight capacity here is the actual
file length. No claim concerns working memory, executable size, a full
diffusion model or an encoder.

## What was serialized?

| Item | Count and representation | Bytes |
|---|---|---:|
| Header | Magic and version, model, alphabet, length, reserved bytes and SHA-256 | 64 |
| Internal weights | 33 × 64 × 9 × 16 twelve-bit indices | 456,192 |
| Internal scales | 33 × 64 × 9 binary16 steps | 38,016 |
| First and last convolutions | (16 + 3) × 64 × 9 binary16 values | 21,888 |
| All biases | (31 × 64 + 3) binary32 values | 7,948 |
| Total | No external tensor or per-model codebook | 524,108 |

The raw FP32 decoder tensors occupy 4,917,772 bytes. The fixed file
is 89.34% smaller. Using four bits for every internal coefficient
with the same number of scales, boundaries and header would require
676,172 bytes. This arithmetic does not rule out other formats or
entropy coding. Each fixed-size internal layer can be located without
decompressing the rest. The reader knows the architecture, packing
order, activation rules and alphabet formula. The timing implementation
constructs a shared 16,384-byte table per alphabet and unpacks a transient
41,472-byte filter bank. Activations and decoder buffers require additional
RAM. The reference loader expands the operands to FP32.

The earlier 30-layer experiment kept three convolutions after
upsampling in FP32. We now fit those layers too, with unsigned
eight-bit inputs. The first and last layers use FP16 storage and
FP32 arithmetic. Biases are unchanged. Each new fit starts from
the same eight calibration images, original weights, step grid,
and per-image activation quantizer. We reuse the same 200 test
images for comparison. This is a new deployment of the same
method, not an independent replication on a new population.

## Isolating three effects

1. **Choosing the alphabet.** Fit all formats with the same solver,
   alternating directions for at most six sweeps. Dense weights
   use all signed three-bit codes. Sparse groups choose two slots
   and signed integers of magnitude at most seven. Mixed groups
   can instead use four integers of magnitude at most three.
2. **Using the calibration data.** Compare the mixed format with
   its own weight-only initializer. Both have identical file size.
   This measures the combined effect of fitting actual layer
   outputs, correcting residual targets and updating group choices.
3. **Executing the file.** All three fitted formats call the same
   integer code with equal table capacity. Changing the alphabet
   changes the fitted filters. It does not skip hardware operations.

## Image-level comparisons

Each entry is a mean over all 200 BSDS500 test photographs, cropped
to 128 × 128. Each network uses the same FP32 encoder within a model
comparison. Clip all outputs to [0,1] before scoring. The columns
distinguish deviation from the uncompressed output from reconstruction
of the original input. MSE is multiplied by one million. SSIM uses
the [same implementation](../../../scripts/pbqp_quartet_quality.py)
as the earlier filter study. See the [TAESD3](taesd3/test.json)
and [TAEF1](taef1/test.json) image-level records.

| Decoder | File | FP32 MSE | FP32 SSIM | Source MSE | Source SSIM |
|---|---|---:|---:|---:|---:|
| TAESD3 | Original | 0 | 1 | 2876.64 | .801 |
| | Dense | 2486.93 | .868 | 3627.25 | .794 |
| | Sparse | 2053.13 | .854 | 2843.83 | .807 |
| | Mixed, before fitting | 4599.04 | .780 | 5545.07 | .720 |
| | Mixed, fitted | 1326.93 | .901 | 2727.59 | .810 |
| TAEF1 | Original | 0 | 1 | 2767.90 | .819 |
| | Dense | 4226.19 | .720 | 4851.09 | .701 |
| | Sparse | 3799.59 | .742 | 4402.98 | .722 |
| | Mixed, before fitting | 7439.03 | .597 | 8167.11 | .579 |
| | Mixed, fitted | 3075.57 | .780 | 3727.51 | .755 |

Relative MSE decreases of the fitted mixed file, with 95% paired
bootstrap intervals (5,000 image resamples, seed 1023). A win means
a lower error on that image. Raw records include summed gains and
losses. Intervals condition on one calibration and model per comparison.

| Reference | Competing file | TAESD3 decrease % | Wins | TAEF1 decrease % | Wins |
|---|---|---:|---:|---:|---:|
| FP32 | Dense | 46.64 [43.88, 49.53] | 200 | 27.23 [25.95, 28.62] | 200 |
| FP32 | Sparse | 35.37 [34.71, 36.07] | 200 | 19.06 [18.32, 19.82] | 200 |
| FP32 | Mixed initializer | 71.15 [69.82, 72.53] | 200 | 58.66 [57.28, 60.06] | 200 |
| Source | Dense | 24.80 [22.26, 27.57] | 200 | 23.16 [22.01, 24.39] | 200 |
| Source | Sparse | 4.09 [3.17, 5.06] | 155 | 15.34 [14.73, 15.97] | 200 |
| Source | Mixed initializer | 50.81 [48.83, 52.80] | 200 | 54.36 [53.02, 55.75] | 200 |

The source comparison with the original FP32 network is mixed.
TAESD3 reduced mean source MSE by 5.18% and won 122 images. TAEF1
increased it by 34.67% and won only ten. The compressed model is
not a general quality improvement over FP32. None of the scores
evaluates text-conditioned image generation.

## Time and replay checks

| One thread, median ms | [TAESD3, EPYC 9V45](taesd3/timing.json) | [TAEF1, Xeon 6975P-C](taef1/timing.json) |
|---|---:|---:|
| Original FP32 | 36.510 | 46.733 |
| Dense | 18.322 | 26.901 |
| Sparse | 18.336 | 26.922 |
| Mixed | 18.347 | 26.858 |

On the same host, for the same model, the paired ratios of dense
time to mixed time were 0.999 [0.992, 1.006] and 1.003 [0.998, 1.005].
For sparse time over mixed time they were 0.998 [0.994, 1.005] and
1.003 [0.997, 1.006]. Intervals include one. This is not a formal
equivalence test. Relative to FP32, packed execution gave median
ratios of 1.969 [1.958, 2.022] and 1.741 [1.735, 1.746]. These are
CPU kernel results against PyTorch FP32. The PBQP search changes
the codes offline. It does not account for the execution speedup.
The earlier oneDNN comparison concerned 30 layers, not these files.

The [TAESD3](taesd3/hybrid_6.json) and [TAEF1](taef1/hybrid_6.json)
records include every layer and file hash. Fitting and checking took
14.26 and 13.00 seconds, including 0.88 and 1.21 seconds of search
on four CPU threads. Each fit checks its local quadratic against
direct FP64 convolution. The reference reader reproduced the planned
outputs bit for bit on all eight calibration images. The loader
rejected a truncated file and a one-bit payload change. In a separate
process, all four packed files ran on a fixed latent tensor before
the encoder and original weights were read for scoring. Quality uses
four images per batch. Timing uses one image, three warm-ups and
24 rounds in shuffled order with the [same timer](../../../scripts/pbqp_filter_runtime.py).
It includes decoder execution from resident packets and excludes
file loading, encoding and output clipping.

[Run 52132655911](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52132655911) ·
[Workflow and pinned inputs](https://github.com/Vokerlee/tensor-inference-experiments/blob/da44af1ae430b753f3660c52a15b0624006529aa/.github/workflows/pavt-packet.yml) ·
[Reader](../../../scripts/pbqp_packet.py) ·
[Fit and replay](../../../scripts/pbqp_packet_eval.py).

Run the workflow commands to regenerate the four weight files under
`out/`. The report retains the measurements and identities, not
redistributed checkpoints. The deployment reader requires a matching
architecture definition and libraries. Its CPU comparison targets
the recorded x86 instruction sets.
