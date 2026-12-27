# Exact expansion of twelve-bit codes to a standard INT8 convolution

[Decoder files](../2026-12-27-pbqp-packet/README.md) ·
[Runtime controls](../2026-12-27-pbqp-runtime/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Decision

One file can support two deployments. Unpack a layer on demand when
memory is scarce, or expand all 33 inner convolutions once and use
oneDNN when the decoder will be reused. For the second path align
the scales before optimizing the codes. No second weight rounding
is then necessary. The storage and compute formats serve different
purposes. A dense INT8 kernel still processes zeros.

## When is exact expansion possible?

The file has nine FP16 steps per output channel, one at each tap.
The tested library path has one step per channel. For each of the
576 decoded coefficients in one row let T be its signed value
multiplied by 2^24. These are integers because binary16 steps are
multiples of 2^-24 and the codes are small integers. For a nonzero
row let g be the gcd of their absolute values. Choose byte codes
T/g and a step g times 2^-24. This uses the smallest possible peak
integer. Indeed any other exact vector of integer codes must be a
positive scalar multiple of T/g for a positive step. An integer
combination of the primitive entries equals one, so that scalar
must itself be an integer. A zero row always fits.

Thus the necessary and sufficient condition in real arithmetic is
max(abs(T))/g <= L for a symmetric limit L. The reader also checks
the actual FP32 products bit for bit. We use L=127 on hosts advertising
VNNI and 63 on the fallback path to avoid pair saturation
(2 × 255 × 63 = 32,130). The float64 layer checks still apply.

## Constructing a usable file

Start from nine independently selected steps. Search a local grid
of 96 candidate base steps per row. Multiply each by the nearest
positive integer to each desired ratio, bounded by floor(L/D),
where D is 4 for dense or 7 for either other format. Select the
base minimizing squared step discrepancies weighted by the sum of
squared initial codes at that tap. The base has at most six binary
significand digits and each multiplier has at most five. Check
that all products survive FP16 storage exactly. Recompute the initial
codes, then use the same six-sweep conditional PBQP procedure. This
is a sufficient construction. It does not find the best grid.
The fit is specialized to the integer limit known at export.

Each file has 524,108 bytes. The two boundary convolutions retain
the original FP16 storage and FP32 execution. We regenerated all
files in these jobs and used the same eight calibration images.
The second-rounding control fits unconstrained steps, then rounds
the decoded weights to one INT8 scale at load. No unconstrained
row passed the exact test in any of the six fits. Every aligned fit
passed on all 2,112 rows. Before scoring, each library convolution
was checked on a calibration example against a direct float64 sum
for the actual weights used. Largest absolute error was below 0.000005.

## Complete decoder after loading

MSE × 10^6 on 200 BSDS500 test photographs at 128 × 128. Source
compares with the image, deviation with the original clipped FP32
decoder. Paired times use a separate eight-input cycle. Each pair
of rows for the same file uses precisely the same stored codes.

| Weights and execution | TAESD3 source | Deviation | ms | TAEF1 source | Deviation | ms |
|---|---:|---:|---:|---:|---:|---:|
| Original FP32 | — | 0 | 97.52 | — | 0 | 57.88 |
| Dense, second rounding | 3652 | 2515 | 57.13 | 4836 | 4217 | 26.09 |
| Dense, aligned | 3566 | 2426 | 56.91 | 4884 | 4266 | 26.07 |
| Two-slot, second rounding | 2827 | 2055 | 56.83 | 4407 | 3804 | 26.21 |
| Two-slot, aligned | 2842 | 2035 | 57.11 | 4392 | 3788 | 25.85 |
| Mixed, independent, unpack per layer | 2715 | 1321 | 82.06 | 3727 | 3076 | 33.06 |
| Same file, second rounding | 2772 | 1354 | 57.09 | 3745 | 3091 | 26.07 |
| Mixed, aligned, unpack per layer | 2698 | 1301 | 82.05 | 3664 | 3020 | 32.99 |
| Same file, exact INT8 expansion | 2698 | 1302 | 56.91 | 3664 | 3021 | 26.10 |

In the mixed format, alignment lowered mean source MSE against the
second-rounding path by 2.64% (paired 95% bootstrap interval 2.23–3.08,
182 wins) and 2.17% (1.54–2.79, 137 wins). This comparison changes the
fit too. The change was unfavorable for one dense and one two-slot case.
Within the aligned library path, mixed codes reduced source MSE by
24.34% and 24.97% against dense and 5.07% and 16.57% against two-slot.
Changing the arithmetic order slightly changes decoder outputs even
when the expanded coefficients are exact.

The speed difference comes from switching execution paths. With
or without a second rounding the library takes about the same time.
The 33 resident byte arrays alone have 1,216,512 coefficients before
library-specific packing, scales, biases, boundaries and activations.
This is not a 512 KiB working set. Prepacking and load time are
excluded. These tests do not establish an advantage for a single call.

## Reproduction

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52135755175) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/f85cf2e13644fbb3fb9e80e360b62758bf727317/.github/workflows/pavt-grid.yml) ·
[Scale construction](../../../scripts/pbqp_lattice.py) ·
[Evaluation](../../../scripts/pbqp_expand.py).

Use the [EPYC 7763 records](taesd3/) for TAESD3 and the
[Xeon Platinum 8573C records](taef1/) for TAEF1. Different hosts
preclude a cross-model timing comparison. Each timing is the median
of 24 shuffled rounds, one thread and batch one. Ratios in timing.json
use the independent packed file as denominator. Each test.json
stores paired observations in sorted image order and both directions
of the comparisons. Fits include layer checks and file hashes.
The initial reader enumerated only the residual paths, so the first
run failed the count check. The recorded rerun covers all 33 sites.
