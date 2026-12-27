# Which dimension should share the four workers?

[Standalone reader and export](../2026-12-27-pbqp-reader/README.md) ·
[Search algorithms](../2026-12-27-pbqp-repeated/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Parallelizing independent feedback orders gave faster preparation
than parallelizing only output channels within an order. The latter
leaves nine factorizations in sequence. Both schedules use the same
residual search across output channels after all proposals are ready.
The best measured schedule took **26.75 s for TAESD3** on an AMD
EPYC 7763 and **17.75 s for TAEF1** on a Xeon 8573C. Compare methods
within each host. The two CPUs and models are confounded across hosts.

## Scheduling alternatives

A convolution has 64 output channels. Each of the nine spatial
orders gives a different factor shared across the channels. Every
order depends on the layer input, but no order uses another order's
output. The layer's exact solver needs all proposed rows. The next
layer then uses the actual selected output. The parallel dimension
can therefore change twice inside each layer.

| Schedule | Proposal construction | Exact search |
|---|---|---|
| Process | Nine sequential calls to an executable, each with four row workers | 4 workers |
| Serial | In-process library, one order and one row at a time | 1 worker |
| Rows | Same library, one order at a time, four workers over rows | 4 workers |
| Orders | Same library, up to four concurrent orders with one worker each | 4 workers |

The serial control changes only the two discrete stages. Common tensor
operations still use up to four threads. OpenBLAS uses one. The order
pool explicitly initializes one PyTorch thread per task. The driver
checks that the main thread has four and that each concurrent task has
one. Collect results by the original order index before constructing
pair tables. No search runs concurrently with proposal construction.

## Paired file preparation

Use the original eight photographs and the same timing boundary as
the matched exact writer comparison. Shuffle the four schedules with
seed 411 in each of six rounds. Discard round one after its additional
three-label checks. All 24 assignment digests and all 24 file digests
matched within each model. Check every reloaded file on the original
calibration inputs. The TAEF1 SHA-256 also matches the exact file
evaluated on the [third shard](../2026-12-27-pbqp-third/fits.json).

| Model | Schedule | Proposals, s | Search, s | Complete fit, s | Total time / orders |
|---|---|---:|---:|---:|---:|
| TAESD3 | Process | 12.170 | 4.625 | 34.620 | 1.289 [1.267, 1.301] |
| | Serial | 9.411 | 9.098 | 36.316 | 1.352 [1.336, 1.373] |
| | Rows | 8.654 | 4.626 | 31.190 | 1.166 [1.156, 1.168] |
| | Orders | 4.513 | 4.625 | 26.751 | 1 |
| TAEF1 | Process | 13.106 | 2.491 | 25.986 | 1.461 [1.450, 1.464] |
| | Serial | 9.752 | 4.935 | 24.971 | 1.415 [1.407, 1.423] |
| | Rows | 8.824 | 2.493 | 21.863 | 1.228 [1.221, 1.246] |
| | Orders | 4.869 | 2.493 | 17.747 | 1 |

Each timing is a median. Ratios use the five within-round comparisons
and brackets show the minimum and maximum. Against rows, parallelizing
the orders accelerated proposal construction by 1.91× and 1.81×.
Against the serial control it accelerated this stage by 2.09× and
1.99×, respectively. All schedules fit identical bytes. Their speed
ratios cannot be multiplied by ratios from separate solver benchmarks.

## Use in a fresh process

The [CLI test](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52162021182)
runs the new library and previous executable writers independently
and compares their bytes before checking native execution. Both
models passed on additional hosts. The CLI's executable route also
runs three-label diagnostics, so these one-off times should not be
used to isolate the effect of scheduling.

[Matched run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52160188512) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/da76ff7d2ae537b8f95c5320ca1c4c8fde7e540a/.github/workflows/pavt-parallel.yml) ·
[Driver](../../../scripts/pbqp_parallel_fits.py) ·
[TAESD3 rounds](taesd3/parallel.json) · [TAEF1 rounds](taef1/parallel.json) ·
[CLI, TAESD3](taesd3/cli.json) · [CLI, TAEF1](taef1/cli.json).
