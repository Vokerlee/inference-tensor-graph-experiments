# Batched patch control and worker scaling in complete decoder export

[Derivation and border correction](../2026-12-27-pbqp-moments/README.md) ·
[Direct CPU reader and writer](../2026-12-27-pbqp-direct/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

At four threads, using corrected correlations instead of one large
patch matrix reduced total export time in all five pairs per host.
The median ratios were 1.09× and 1.45×. On each host every exported
file had the same digest, even as the number of threads changed.
The best measured thread count for complete export differed between
hosts. Selecting codes alone was fastest with four on both.

## Paired fits

A single process prepares all eight calibration latents once.
We compare three ways to form the patch and target products in FP64.

- Patch uses a separate unfold and matrix product per image.
- Batch materializes all nine taps in contiguous channel order for
  all eight images at once. One matrix product forms the entire Gram
  matrix. A second forms the target cross term.
- Reuse uses 13 displacements, row, column and corner corrections
  and nine target displacements. It never writes the full patch tensor.

All paths use one-pass mixed feedback and the same C++ prefix search.
In each round we shuffle the five configurations, setting PyTorch and
OpenMP thread counts together outside the timer. The NumPy BLAS cap
is one. Each method has one warm-up followed by five measurements.
The timer covers fitting all 33 inner convolutions with the original
targets, error checks, boundary parameters, encoding and writing the
524,108-byte file. It excludes package imports, latent preparation
and the subsequent reload and equality check. Stage medians do not
sum to the total. Selection is included in complete time.

| Decoder / CPU | Method | Threads | Statistics s | Selection ms | Complete s |
|---|---|---:|---:|---:|---:|
| TAESD3 / EPYC 7763 | Patch | 4 | 11.084 | 71.5 | 20.272 |
| | Batch | 4 | 9.957 | 76.0 | 19.227 |
| | Reuse | 1 | 10.214 | 164.1 | 27.245 |
| | Reuse | 2 | 6.654 | 97.3 | 16.793 |
| | Reuse | 4 | 8.103 | 75.9 | 17.590 |
| TAEF1 / Xeon 6975P-C | Patch | 4 | 6.110 | 69.5 | 12.059 |
| | Batch | 4 | 5.695 | 71.2 | 11.836 |
| | Reuse | 1 | 4.292 | 146.0 | 17.823 |
| | Reuse | 2 | 2.482 | 88.4 | 9.396 |
| | Reuse | 4 | 2.225 | 70.6 | 8.078 |

## Paired ratios

The denominator is the four-thread reuse time in the same round.
Each entry shows the median followed by the observed range of the
five ratios. A value below one means the numerator is faster.

| Numerator | TAESD3 total | TAEF1 total |
|---|---:|---:|
| Patch, 4 | 1.158 [1.144, 1.171] | 1.493 [1.435, 1.508] |
| Batch, 4 | 1.093 [1.066, 1.108] | 1.453 [1.371, 1.497] |
| Reuse, 1 | 1.574 [1.528, 1.594] | 2.105 [2.077, 2.248] |
| Reuse, 2 | 0.964 [0.938, 0.970] | 1.149 [1.118, 1.199] |

At the statistics stage alone the batch-to-reuse ratios were
1.229 and 2.569. The matched four-thread result includes the
change in storage and product dimensions as well as avoiding
duplicate arithmetic. It survives the control for per-image dispatch.
Different models ran on different hosted CPUs. The variation in the
gain cannot be attributed to the decoder alone. We have no counters
identifying the bottleneck on the EPYC host.

## Checks and reproducibility

Both batched and corrected products matched every entry on sixteen
small integer examples against per-image extraction. On real layers
the maximum absolute entry discrepancy divided by the greater of
one and the reference peak was below 4.3 × 10⁻¹⁴. The warm-up outputs
had zero MSE against the patch control and the checked reload
reproduced the calibrated output in every trial. Identical hashes in
these two jobs do not guarantee identical rounding across machines.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52142803466) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/13e3fa8c3f9ee31d403eedac08a2e7e892df3540/.github/workflows/pavt-batching.yml) ·
[Benchmark](../../../scripts/pbqp_batched_export.py) ·
[TAESD3](taesd3/batch.json) · [TAEF1](taef1/batch.json).
The [writer](../../../scripts/pbqp_preview.py) accepts
`fit --statistics patch`, `batch` or `reuse` with the same
inputs and direct search library. Patch remains the default.
