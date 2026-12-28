# What does exact allocation buy over a local heuristic?

[Paired export](../README.md) · [Runner](../../../../scripts/pbqp_premium.py) ·
[Independent audit](../../../../scripts/pbqp_export_check.py) ·
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52219785703)

The equal-output speedup over another exact solver does not price the
decision to require exactness. Compare with nine-start two-site descent.
Each solver writes its own complete file. Neither the fitted graphs in
later layers nor the resulting bytes must agree. Each model uses a
single host and four workers per method. Exclude one warm-up pair and
retain twelve interleaved pairs, with each method first six times.
Check hashes within each method and reload both files.

On each of the two fitting trajectories, compare both solvers at a
fixed layer input. Only the designated solver supplies downstream
inputs. Retain all strict integer misses across 33 layers of 64 filters.
Recompute the local preactivation mean squared error for each photo
and filter in double precision. For each filter average over the eight
photos first, then divide the difference by the heuristic error.
Repeat with eight disjoint photos previously used in a separate
calibration study. The latter comparison uses no refitting.

[TAESD3](taesd3/premium.json) · [TAEF1](taef1/premium.json).
Each directory contains both trajectory records, the host environment
and the complete paired timings. Image names and hashes are in the
timing record. Regenerate using the
[workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/1c870c7f79cf1be5bc053f4ce5dc1f32516d6bc4/.github/workflows/pbqp-premium.yml).

## How much extra time?

| Decoder | CPU | Pair export (s) | Exact export (s) | Paired overhead, median [range] | Pair graph (s) | Exact graph (s) |
|---|---|---:|---:|---:|---:|---:|
| TAESD3 | Xeon 6973P-C | 12.852 | 13.951 | 8.41% [4.13, 11.62] | 0.030 | 0.861 |
| TAEF1 | Xeon 6975P-C | 11.288 | 12.027 | 6.56% [4.90, 8.42] | 0.034 | 0.705 |

Times are separate medians. Compute each percentage before summarizing
pairs. These are preparation times, including graph setup and solution.
The heuristic won every timing round. Its graph step is much cheaper.
Most of the cost of file preparation lies elsewhere.

## Do local improvements transfer?

| Decoder | Fixed upstream choices | Strict misses / 2,112 | Median fitted gain | Other photos, median gain | Other photos, wins / losses | Positive median on individual photos |
|---|---|---:|---:|---:|---:|---:|
| TAESD3 | Pair | 77 | 0.187% | −0.240% | 36 / 41 | 3 / 8 |
| TAESD3 | Exact | 91 | 0.319% | 0.002% | 46 / 45 | 5 / 8 |
| TAEF1 | Pair | 83 | 0.094% | −0.057% | 40 / 43 | 4 / 8 |
| TAEF1 | Exact | 94 | 0.119% | 0.325% | 55 / 39 | 7 / 8 |

Positive gain denotes lower error with exact assignment. Each row
conditions on its own strict misses. Filters and photos share inputs,
and the two trajectories can contain the same graphs. Treating the
four rows as independent trials or pooling their wins is inappropriate.
Median gain is negative for both pair trajectories on the other photos.
Even the sign can be sensitive to aggregation. For TAEF1 with the pair
trajectory, the median across layers of within-layer medians is +0.159%.

These observations reject a positive transfer claim across trajectories.
Exact search is useful when comparing solvers at the same optimum or
measuring the remaining room for local improvements. If only file
preparation time matters and exactness is optional, use the heuristic
in this comparison. None of these local measurements estimates the
final image error.
