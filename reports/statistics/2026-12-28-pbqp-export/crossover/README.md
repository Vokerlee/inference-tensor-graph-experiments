# Do both decoders benefit on the same host?

[Parent study](../README.md) · [Run and job order](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52235294123) · [Frozen driver](https://github.com/Vokerlee/tensor-inference-experiments/blob/e55b2f258b576aa35dadc7caca23bf3b8fadb791/scripts/pbqp_volume_trial.py)

The original twelve rounds per decoder used different hosts. Here
both hosts run both decoders. Both methods have four workers and
start from the same weights and eight confirmation images for each
decoder. One method splits the graph into triples after label
elimination. The other searches with a residual bound in volume order.

| First decoder on host | CPU | Decoder timed | Triples (s) | Residual (s) | Median paired ratio | Range |
|---|---|---|---:|---:|---:|---:|
| TAESD3 | Xeon Platinum 8370C | TAESD3 | 111.736 | 20.400 | 5.47 | 5.43–5.60 |
| TAESD3 | Xeon Platinum 8370C | TAEF1 | 103.336 | 21.277 | 4.86 | 4.80–4.89 |
| TAEF1 | EPYC 9V74 | TAEF1 | 95.392 | 20.902 | 4.56 | 4.42–4.59 |
| TAEF1 | EPYC 9V74 | TAESD3 | 103.946 | 21.643 | 4.81 | 4.76–4.86 |

Seconds are medians from preparation to file close. Divide the two
times in each pair **before** summarizing ratios. Exclude one warm-up
pair per cell. In the next four pairs volume runs first, second,
second, first for TAESD3. TAEF1 reverses those positions. All 16
paired ratios exceed one. The rows describe two sessions. CPU type
and decoder order vary together so no isolated effect of either is
identifiable.

## What repeats?

For each cell all ten exports agree on the digests of the integer
cost tables, assignments and output files, including warm-up. Between
hosts **all three digests differ for both decoders**. The image
digests match. The logs do not isolate the first numerical difference
in the calibration pipeline. Replaying a captured graph is a different
test from regenerating its costs from photographs.

## Replay

Run the [confirmation workflow](../../../../.github/workflows/pbqp-volume.yml)
with study `paired`. Hosted machines may differ. The outer directory
identifies the decoder run first. Its two subdirectories each contain
`images.json`, `volume.json` in execution order with times in nanoseconds,
and `counts.json` with integer search counts. From the repository root
check all four cells and the comparison with the original images using

```sh
python3 scripts/pbqp_export_check.py reports/statistics/2026-12-28-pbqp-export
```
