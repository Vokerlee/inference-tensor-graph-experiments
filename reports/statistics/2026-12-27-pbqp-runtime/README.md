# Running the mixed filter codes in an image decoder

[Application map](../2026-12-27-pbqp-applications/README.md) ·
[Code and controls](../2026-12-27-pbqp-quartet/README.md) ·
[Offline solver cost](../2026-12-27-pbqp-prefix/README.md) ·
[Effect of retuning](../2026-12-27-pbqp-coupling/README.md)

## Decision

Does a fixed set of twelve-bit codes remain useful after including the
work of unpacking filters, quantizing activations on each image and
computing the complete decoder output? All measurements here are CPU
measurements. The solver runs once during preparation.

### How the weights reach the arithmetic units

Each residual convolution has 64 output channels and nine spatial taps.
For each channel and tap we read 16 four-weight indices and one FP16
scale. Two indices occupy three little-endian bytes. The entire packet
occupies 14,976 bytes per layer or **449,280 bytes** for all 30 layers.
A single 15,004-byte table maps each index to four signed bytes. This
table is shared across layers. Zero entries participate in dense byte
dot products. There is no sparse instruction or integer multiplication
of three-bit operands.

The transient bank costs 41,472 bytes per invocation (36,864 byte
coefficients, 576 int32 sums, 576 FP32 scales). Keeping all 30 banks
costs 1,244,160 bytes. A temporary padded activation takes
64(H+2)(W+2) bytes per image. The comparison counts filter bytes, not
peak memory. The harness keeps several controls in memory at once.

Each input image uses a dynamically measured peak. The first convolution
in a branch maps signed codes to bytes with zero point 128. Subsequent
inputs after ReLU use zero point 0. For a tap we take a 64-term unsigned
by signed dot product, subtract the zero point times the weight sum,
apply the two scales and accumulate in FP32. Every AVX2 pair has
magnitude at most 3,570 before widening. The 512-bit VNNI kernel
accumulates eight spatial positions and 16 output channels at a time.
The 256-bit variants use four positions and eight channels.

## One-thread times for complete decoders

Milliseconds per 128 by 128 output, batch one. Each column represents
a separate hosted job. Each row gives the median of 24 calls in that job.
AVX2 and the native 256-bit paths use the same blocking. The wide path
also changes the blocking. This is a comparison of implementations,
not a measurement of vector width in isolation.

| Path | TAESD3, Xeon 6975P-C | TAESD3, EPYC 9V74 | TAEF1, Xeon 8573C |
|---|---:|---:|---:|
| Original PyTorch FP32 | 45.774 | 83.097 | 55.846 |
| Floating-point emulation of the codes | 71.240 | 92.879 | 82.367 |
| AVX2 packed | — | 67.750 | 66.223 |
| AVX2 cached | — | 58.155 | 61.230 |
| Native 256-bit packed | 44.590 | 53.303 | 54.701 |
| Native 256-bit cached | 43.194 | 50.836 | 52.239 |
| 512-bit VNNI packed | — | 39.855 | 35.962 |
| 512-bit VNNI cached | — | 37.992 | 33.638 |

The paired FP32/packed ratios for the wide kernels were 2.085
(95% interval 2.080–2.091) and 1.552 (1.532–1.563). Retaining all
decoded weights shaved about 5% and 7% from the packed times. AVX2
lost to FP32 on the Xeon 8573C. The initial narrower TAESD3 test on
the Xeon 6975P-C gave only 1.026 (1.023–1.027). Neither the hardware
nor the calibration statistics are identical across jobs.

### What changes in the output?

For each layer we check the byte result on its emulated input against
a direct FP64 convolution of the rounded inputs and weights. Maximum
absolute differences over the 30 checks were 3.15e-6, 3.15e-6 and 4.75e-6
or less in column order. All available integer paths produced identical
decoder outputs on the first calibration image and first test batch of
four. We did not test bitwise equality on every image.

Mean squared deviation on the [200 frozen BSDS500 test images](../2026-12-27-pbqp-prune/test/test.json),
after clipping each decoder output to [0,1], in millionths.

| Reference and candidate | TAESD3, 6975P-C | TAESD3, 9V74 | TAEF1, 8573C |
|---|---:|---:|---:|
| Original and packed | 985.06 | 981.09 | 2766.44 |
| Original and emulated | 985.21 | 980.64 | 2766.77 |
| Emulated and packed | 9.12 | 9.05 | 9.14 |

The two errors relative to FP32 can be close while the outputs differ.
This is why the third row is measured directly. These runs score batches
of four. The reference and all candidates for a given image receive the
same latent tensor. They do not measure text-to-image quality.

## A stronger control with byte weights

The [oneDNN path](../../../scripts/pbqp_native_runtime.py) keeps
prepacked weights, one FP32 step per output channel and FP32 output.
Activation rounding and zero points match the packet implementation.
Weight steps use the per-channel peak divided by the positive limit
shown below. The layer checks use two input amplitudes. Both are
compared with a direct FP64 convolution of the rounded operands.
Every included control passed the 1e-4 absolute error gate with a
maximum below 3.5e-6.

| Same-job comparison | TAESD3, 8573C | TAEF1, EPYC 9V45 | TAESD3, EPYC 7763 |
|---|---:|---:|---:|
| oneDNN positive weight limit | 127 | 127 | 63 |
| FP32, ms | 59.156 | 38.533 | 96.784 |
| oneDNN, ms | 32.505 | 18.618 | 64.092 |
| Packed 256-bit, ms | 59.581 | 34.420 | 82.030 |
| Packed 512-bit, ms | 38.039 | 23.028 | — |
| oneDNN MSE × 10⁶ | 51.99 | 233.80 | 93.49 |
| Packet MSE × 10⁶ | 984.95 | 2774.84 | 972.39 |

Each library comparison scores the 200 test images one at a time.
The 512-bit implementation was slower than oneDNN on both hosts that
supported it. Paired oneDNN/packet ratios were 0.851 [0.836, 0.858]
and 0.805 [0.802, 0.820]. On the 7763 the ratio for 256 bits was
0.783 [0.780, 0.785]. The larger byte model wins on both time and
fidelity. The packet's benefit is storage. The library uses 1,105,920
weight bytes and 7,680 scale bytes before backend packing, against
449,280 bytes plus a shared 15,004-byte table. This is a 58.3%
reduction including the table. The library may use additional storage
internally. The controls differ in scaling granularity, preparation
and kernel, so the results do not isolate one optimization.

### Rejected pilot

The first TAEF1 job with unrestricted byte weights stopped before
timing. The two check errors were 0.45817 and 0.17181. Its CPU model
was not recorded before failure, so the cause is undetermined. Its
paired TAESD3 job passed and is included. The revised wrapper logs
the processor before timing and uses a conservative range on machines
without VNNI. With magnitude at most 63 even a pair of full-scale byte
products fits in a signed 16-bit intermediate (32,130). The failing
job provides no evidence about speed.

## Reproduce the comparison

Use the engine revision recorded by the gitlink in each experiment
tree. The workflows pin decoder sources, checksums, image revisions,
CPU PyTorch 2.11.0, Python 3.12.16 and supporting packages. Each
directory preserves the CPU, compiler, frozen packages, raw timing in
nanoseconds and paired errors in the lexicographic test order.
The filter comparison also includes the 30 layer records.

| Job | Archive | Source and commands |
|---|---|---|
| [Initial TAESD3 run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52128523078) | [Initial](initial/timing.json) | [Narrow kernel](https://github.com/Vokerlee/tensor-inference-experiments/blob/0c75dd5b304fc83d023649d32d604b5c55983637/.github/workflows/pavt-integer.yml) |
| [Vector widths](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52129346753) | [TAESD3](width/taesd3/timing.json), [TAEF1](width/taef1/timing.json) | [Kernel builds and replay](https://github.com/Vokerlee/tensor-inference-experiments/blob/589d23acd9b10f6a91d414ce8df1545f9806f0f5/.github/workflows/pavt-integer.yml) |
| [First library check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52130229796) | [TAESD3](pilot/timing.json) | [Full range check](https://github.com/Vokerlee/tensor-inference-experiments/blob/8e83eaa4f328797a9f48ccf6cba68febdf578364/.github/workflows/pavt-native.yml) |
| [Library control](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52130545835) | [TAESD3](library/taesd3/timing.json), [TAEF1](library/taef1/timing.json) | [Validated library path](https://github.com/Vokerlee/tensor-inference-experiments/blob/a8724b0181d6c5739e41a020dbd20ca86e3192fe/.github/workflows/pavt-native.yml) |

Run the [solver](../../../scripts/pbqp_quartet.cpp) offline with
contraction disabled. The [runtime](../../../scripts/pbqp_filter_runtime.cpp)
uses explicit fused multiply-add operations for scaled partials.
The [driver](../../../scripts/pbqp_filter_runtime.py) keeps the
networks resident and times three warm-ups followed by 24 shuffled
rounds (order seed 303), cycling through eight calibration latents.
Inputs are already channels-last and outputs are checked outside the
timer. Python dispatch, activation rounding and allocation inside
the decoder count. Encoder, I/O, output clipping and fitting do not.
The intervals resample paired rounds 5,000 times (seed 954) and give
the 2.5th and 97.5th percentiles of the median ratio. They describe
repeatability on that virtual host, not variation over deployments.

The library [wrapper](../../../scripts/pbqp_native_runtime.py) uses
the same input quantizer without a padding copy. Compare only within
each recorded job. The original FP32 path uses PyTorch eager mode
with its default CPU backend. No timing here establishes a GPU gain,
a solver-induced inference speedup, or transfer to arbitrary shapes.
