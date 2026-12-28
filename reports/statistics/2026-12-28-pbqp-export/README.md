# Full PBQP export at identical graph costs and file bytes

[Disjoint calibration check](#recheck-against-elimination-on-disjoint-calibration-images) ·
[Certified stopping and relative loss](tolerance/README.md) ·
[Cost of exactness over pair descent](premium/README.md) ·
[Stopping before the proof](discovery/README.md) ·
[Agreement of local starts](consensus/README.md) ·
[Minimum improving moves](radii/README.md) ·
[Application map](../2026-12-27-pbqp-applications/README.md) ·
[Vertex-order development](../2026-12-28-pbqp-geometry/README.md) ·
[Independent audit](../../../scripts/pbqp_export_check.py)

## Result

A corrected residual bound with folded contributions and a regularized
volume order produced the same complete files as exact search over
triples. Under the same proposal schedule, median paired complete
export speedups against that control were 6.43× for TAESD3 and 6.33×
for TAEF1. Changing only the vertex order accelerated the C++ solver
by 5.40× and 3.54×. The complete writer benefits much less from this
last change because the surrounding tensor operations still run.

## Two controlled comparisons

Each table has a separate host per checkpoint. Compare rows only
within each host and table. Each schedule refits all 33 convolutions
from the same initial checkpoint and eight encoded photographs. One
graph is solved for each of 64 output channels per convolution.
After one warm-up, five shuffled rounds time the full writer through
file close. The file is then read and tested against the fitted
decoder on its calibration inputs. Every fit checks graph, decision
and file SHA-256 digests, including label choices under ties. File
size is 524,108 bytes. The two jobs for each table used two reported
cores with two logical threads each. Inputs, dependency pins, build
flags and compiler are retained with the runs.

These are CPU export measurements. No solver timing measures model
inference or the quality of a prediction. See the [transfer tests](../2026-12-27-pbqp-domain/README.md)
before attributing any image benefit to exact local fitting.

### Scheduling, bounds and dominance elimination

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199670032) ·
[Driver](../../../scripts/pbqp_same_host.py) ·
[TAESD3, Xeon 6973P-C](schedules/taesd3/comparison.json) ·
[TAEF1, EPYC 9V74](schedules/taef1/comparison.json)

Times are medians in seconds for allocation including solver setup and
for the whole export. Ratios divide each total by the folded reference
in the same round and then take the median.

| Method | TAESD3 allocation | Total | Ratio | TAEF1 allocation | Total | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Split | 68.92 | 80.61 | 5.61 | 97.38 | 117.00 | 5.54 |
| Reduced | 54.35 | 65.88 | 4.60 | 71.67 | 91.45 | 4.31 |
| Direct | 3.14 | 14.80 | 1.04 | 2.37 | 22.03 | 1.04 |
| Folded | 2.65 | 14.36 | 1 | 1.68 | 21.10 | 1 |
| Serial selection | 5.14 | 20.19 | 1.41 | 3.15 | 26.88 | 1.26 |
| Parallel rows | 2.61 | 16.92 | 1.19 | 1.68 | 24.69 | 1.16 |

Split uses three lists of triples. Reduced eliminates strictly dominated
labels and aliases before enumerating surviving triples. Direct and
folded use the same physical order and triangular residual bound.
Folding moves repeated inner products into the corrected tables after
shifting their minima. Every direct and folded traversal had the same
total number and maximum number of prefix visits. The serial selection
control uses one worker during both proposal generation and solving.
Other tensor operations retain their four-thread limit. Parallel rows
uses four workers within a single proposal order. The other four methods
process different proposal orders concurrently with four workers, then
solve independent graphs with four workers.

### Vertex order chosen before triangularization

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52201680920) ·
[Driver](../../../scripts/pbqp_volume_trial.py) ·
[Ordering](../../../scripts/pbqp_volume.py) ·
[TAESD3, Xeon 6973P-C](ordering/taesd3/volume.json) ·
[TAEF1, Xeon 8573C](ordering/taef1/volume.json)

Each vertex has nine displacement vectors including zero. Center the
vectors and form their Gram matrix in the patch metric. Let t be the
mean squared centered norm over all 81 labels, floored at 1e-18. Rank
vertices by descending log det(I + G/t), preserving original order
on ties. The spread control uses the trace of G. The factor and field
are computed in the chosen order. The search compares tied improved
assignments in the original order, and preserves the initial descent
answer if optimal. Timing includes building the permutation and guide.

| Order | TAESD3 C++ | With setup | Total | TAEF1 C++ | With setup | Total |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 1.941 | 2.341 | 14.586 | 1.224 | 1.684 | 16.329 |
| Spread | 0.415 | 0.856 | 13.225 | 0.379 | 0.883 | 15.628 |
| Volume | 0.365 | 0.809 | 13.037 | 0.344 | 0.863 | 15.418 |
| Volume, one search worker | 0.815 | 1.273 | 13.648 | 0.752 | 1.261 | 15.718 |
| Split | 72.002 | 72.002 | 84.204 | 84.626 | 84.626 | 99.358 |

The C++ column includes constructing corrected tables and the initial
incumbent. The separate setup column adds ordering and factorization.
All methods use four proposal workers. The one-worker control varies
only the search. The complete speedup over the simple spread order
was 1.012× and 1.007×, and the range includes ratios below one.
The largest single graph for TAEF1 required more work under volume
than spread. The ordering is a heuristic.

### Channels outside the pilot

[TAESD3 counts](ordering/taesd3/counts.json) ·
[TAEF1 counts](ordering/taef1/counts.json)

For layer j, starting at zero, channel (23j) mod 64 was used during
development. Exclude these 33 positions from each transfer count below.
This leaves 2,079 channels *in the same model*, not an independent
architecture. Counts include the root and every expanded proper prefix.
Timings in both tables include all 2,112 positions.

| Order | TAESD3 total | Max. | TAEF1 total | Max. |
|---|---:|---:|---:|---:|
| Fixed | 179,318,829 | 7,993,385 | 87,870,061 | 2,084,687 |
| Spread | 31,375,885 | 421,663 | 21,038,580 | 461,850 |
| Volume | 26,620,924 | 358,715 | 18,096,340 | 563,674 |

The volume rule visited fewer prefixes on 1,930 of 2,079 TAESD3
graphs and 1,961 of 2,079 TAEF1 graphs than physical order. The
remaining 149 and 118 graphs required more. Total visits over the
63 nonpilot channels fell in each of the 33 layers on each decoder.

## Independent finite-domain control

[ToulBar2 driver](../../../scripts/pbqp_toulbar.py) · [Raw results](external/toulbar.json) ·
[Host](external/host.txt) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52203629254)

We gave PyToulBar2 1.4.0.3 the 66 [archived pilot tables](../2026-12-27-pbqp-squares/README.md)
and an upper bound from feasible descent, without the residual guide.
Subtracting the minimum from each table preserves the minimizers. Set
a strict ceiling one above the shifted feasible cost. Clipping any entry
at the ceiling cannot affect an optimum because the shifted entries
are nonnegative. Every returned label vector was priced again using
the original signed integers. Costs matched on all 26 of 33 completed
TAESD3 graphs and all 29 of 33 completed TAEF1 graphs. Eleven cases
hit the five-second per-process wall limit including interpreter
startup, library import and modeling. A timeout is inconclusive.
This is a cost check, not a timing ratio against a general solver.

## Audit

From the repository root run
`python3 -B scripts/pbqp_export_check.py reports/statistics/2026-12-28-pbqp-export`.
The checker recomputes all paired ratios, ranges and medians, validates
digests and tests the exclusion of the pilot positions against the
recorded counters. Durations in the archive are nanoseconds. The first
trial in each file is the discarded warm-up.

## Which optima survive cost rounding?

[Audited writer and usage](../../../docs/pbqp-certified-export.md) ·
[TAESD3 rows](audit/taesd3/audit.json) · [TAEF1 rows](audit/taef1/audit.json) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/d34e18c5a60bf6f6604dae2d0cea44660be2a407/.github/workflows/pbqp-audit.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52206560520)

These are separate fits with the original eight photographs. Every
comparison uses the current exact trajectory, with identical proposals,
inputs and scales within each comparison. The writer also reloaded each
524,108-byte decoder. Its output matched the fitted network exactly on
the calibration latents. This is a separate validation run, outside
the timed trials. Cross-host identity is not assumed. The TAEF1 tables
and file digest differ from those in the order experiment.

| Model | Graphs | Better than intact | Better than single | Better than pair | Uncertified by label | Uncertified by code |
|---|---:|---:|---:|---:|---:|---:|
| TAESD3 | 2,112 | 681 | 259 | 91 | 769 | 0 |
| TAEF1 | 2,112 | 595 | 238 | 89 | 807 | 0 |

Counts of strict improvements compare the integer objective against
the best whole proposal, single-position descent and two-position
descent. A failed certificate means some perturbation in the chosen
interval model makes the selected assignment suboptimal. It does not
mean actual rounding changed the filter. With one perturbation per
distinct coefficient lookup, every selected filter remained optimal
under all half-unit entry changes, allowing ties. Treating equal
alternatives as unrelated loses this conclusion on 1,576 graphs.
The uncertainty set covers conversion to integer costs at scale
10^12. It does not include errors in constructing the floating-point
tables, changed calibration inputs or final image quality.

## Recheck against elimination on disjoint calibration images

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52204783206) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/6f967968777a942145ed1514615c38a317b5f7c9/.github/workflows/pbqp-volume.yml) ·
[TAESD3](confirm/taesd3/volume.json) · [TAEF1](confirm/taef1/volume.json)

Use the first eight alternative OpenCV photographs, with hashes disjoint
from the [original inputs](ordering/images.json). Some images have also
been used in other studies. This is a new fit under the frozen rule, not
an unseen architecture or a blind estimate of image quality. Use four
workers in both stages. Each host performed one warm-up and 12 paired
rounds, shuffling the four implementations within each. All trials on
each host agreed on the digests of the integer graphs, assignments and
complete files. Times below are medians, in seconds.

| Model and host | Method | Search | Graph with setup | Full export |
|---|---|---:|---:|---:|
| TAESD3, Xeon 6975P-C | Elimination and split | 57.581 | 57.581 | 69.033 |
| | Physical | 1.585 | 1.945 | 13.453 |
| | Trace | 0.396 | 0.796 | 12.258 |
| | Volume | 0.340 | 0.753 | 12.234 |
| TAEF1, EPYC 9V74 | Elimination and split | 75.093 | 75.093 | 94.895 |
| | Physical | 1.016 | 1.383 | 21.188 |
| | Trace | 0.317 | 0.729 | 20.506 |
| | Volume | 0.275 | 0.699 | 20.479 |

Relative to elimination followed by split, volume reduced graph time
including setup in every round. The median paired ratios were 76.49×
and 107.37×, with ranges 75.46–77.32 and 105.93–108.04. For the entire
export the ratios were 5.64× and 4.64×, with ranges 5.51–5.80 and
4.57–4.73. These compare algorithms at the same worker count, not
one versus four threads. No cross-host ratios are used.

Against physical order, full export ratios fell to 1.104× and 1.035×.
Against trace the ratios were 1.002× and 1.005×, with ranges spanning
one for both. In each model trace had a smaller maximum nonpilot graph
than volume. Changing the residual representation and changing the
order alone answer different questions.

These twelve rounds per decoder describe variation within each original
session. A [two-host replay](crossover/README.md) runs both decoders
on each host. The direction of the gain persists. The digests of the
regenerated tables, assignments and files differ between hosts.
