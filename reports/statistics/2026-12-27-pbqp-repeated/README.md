# Faster exact search changes total preparation time

[Integer residual bound](../2026-12-27-pbqp-squares/README.md) ·
[Alternative guides](../2026-12-27-pbqp-guides/README.md) ·
[Application map](../2026-12-27-pbqp-applications/README.md)

## Result

At identical assignments and file contents, residual search reduced
median total preparation time from about two minutes to 33–34 seconds
per decoder. The stronger table-only solver took 73–77 seconds. A
heuristic writer was faster still, producing a different file.
These are offline fitting times for the nine-order policy. They do
not measure image generation or inference speed.

## Paired measurement

Each decoder ran on a separate hosted AMD EPYC 7763. The starting
state contains the original model and its eight encoded calibration
inputs. Refit all 33 filters from scratch, starting from the same
state in each trial. Include the forward pass, statistics, scales,
nine proposals, cost tables, bound construction, solving, encoding
and writing the file to the local filesystem. Exclude downloads,
library builds, model loading, encoding the photos and the subsequent
reload check. No forced flush to persistent media.

Use one warm-up per method with an independent three-label check.
Shuffle all five methods once per round for five measured rounds
(seed 5914). The JSON order of the methods records the execution
order. Reload each 524,108-byte file and check tensor equality on
its calibration inputs. The four exact writers must also match both
the assignment digest (including scores) and the file SHA-256 across
all six rounds on each machine. Both checks passed. Descent found
different decisions and wrote different bytes on both decoders.

| Algorithm | Search workers | TAESD3 search, s | TAESD3 total, s | TAEF1 search, s | TAEF1 total, s |
|---|---:|---:|---:|---:|---:|
| Project pair minima | 4 | 89.730 | 119.501 | 83.862 | 114.091 |
| Split into triples | 4 | 46.675 | 76.560 | 42.467 | 72.791 |
| Integer residual | 1 | 9.056 | 38.718 | 5.075 | 35.192 |
| Integer residual | 4 | 4.630 | 34.384 | 2.763 | 32.973 |
| Multistart descent only | 4 | 0.014 | 29.473 | 0.016 | 30.159 |

Each entry is a median. Search includes preparation of the bound.
Split uses the uncentered triple relaxation in the [saved-table
comparison](../2026-12-27-pbqp-squares/README.md). Every exact
method starts from the same nine descents. The one-worker control
changes only the search kernel. Common preparations still use up to
four threads. OpenBLAS is restricted to one. Residual guide creation
took 0.566 and 0.575 seconds at four workers, included above.

| Control relative to four-worker residual | TAESD3 total ratio | TAEF1 total ratio | TAESD3 search ratio | TAEF1 search ratio |
|---|---:|---:|---:|---:|
| Projection | 3.471 [3.411, 3.526] | 3.460 [3.412, 3.544] | 19.38 | 30.35 |
| Split | 2.227 [2.156, 2.247] | 2.208 [2.162, 2.279] | 10.09 | 15.37 |
| Residual, one search worker | 1.133 [1.123, 1.139] | 1.075 [1.058, 1.088] | 1.96 | 1.84 |
| Descent, different result | 0.861 [0.840, 0.865] | 0.915 [0.907, 0.940] | — | — |

These are medians of within-round ratios. Brackets give the observed
range, not confidence limits. With the new bound the proposals alone
take about 12 seconds per decoder. An exact choice minimizes a local
objective. Whether it helps final images is a separate question.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52153994868) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/a54ecaa80167cd6e997703eafebadc989d2d71d2/.github/workflows/pavt-repeated.yml) ·
[Driver](../../../scripts/pbqp_order_writer.py) ·
[TAESD3](taesd3/export.json) · [TAEF1](taef1/export.json).
CPU, compiler and Python environment accompany each record.
