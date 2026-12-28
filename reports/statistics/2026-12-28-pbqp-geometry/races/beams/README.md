# Coordinate beams on complete assignments

[Paper experiments](../../../../../docs/pbqp-paper.md) · [Scheduling data](../README.md) ·
[Rebuild](../../../../../.github/workflows/pbqp-beam.yml) · [Independent summary](../../../../../scripts/pbqp_beam_check.py)

## Scope

The [AQLM code update](https://arxiv.org/pdf/2401.06118) motivates the
control. Each step varies one coordinate across all retained assignments,
merges identical assignments and retains the best K distinct candidates,
breaking ties in physical lexicographic order. The scores use the full
integer objective. The procedure does not train codebooks or reproduce
the AQLM compressor. There is no comparison with published AQLM runtimes.

The data come from [one run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52270592512)
at the revision merged as `5cbecdf0`. Both checkpoints use the same eight
image files as the current calibration in the scheduling study. Recomputed
cost-table hashes differ from that study in both cases. Treat this as a
separate fit. For each model, exact search alone determines the inputs of
the next layer. All control costs in that model are evaluated on the same
33 layers of 64 graphs. These are local decisions, not a closed-loop beam
export. Inputs, tables and the exact file have SHA-256 identifiers.

## Protocol

* Physical visits the nine positions in filter order. Volume visits in
  descending order of the regularized log determinant. Both begin with
  the best of nine proposals after coordinate descent.
* Multi and reordered use physical and volume order respectively. From
  each of the nine constant assignments, first run coordinate descent
  then pair descent. Merge alternatives with exactly equal unary costs
  and incident cost rows, choosing the earliest index. Retain up to K
  distinct seeds. The best starting cost is stored as the seed control.
* A sweep visits every coordinate. Stop when the entire sorted population
  after a sweep equals its previous value. Each update includes the
  previous population. Under a fixed tie rule the sorted list can only
  improve or grow, so it must stabilize on a finite graph. Failure to
  converge within 64 sweeps aborts the run.
* Every result was repriced by direct NumPy indexing. For the first
  channel of the first layer, an independent implementation constructs
  and sorts every replacement in both single-seed orders at all widths.

## Strict misses after convergence

| Model and order | 1 | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
| TAESD3, nine starts, physical | 91 | 90 | 87 | 78 | 59 |
| TAESD3, nine starts, volume | 91 | 90 | 82 | 71 | 55 |
| TAEF1, nine starts, physical | 77 | 75 | 72 | 59 | 43 |
| TAEF1, nine starts, volume | 77 | 75 | 68 | 58 | 43 |

The two nine-start orders miss the optimum on different graphs in
general. Neither width nor order yields a certificate. Equal cost with
different labels counts as success. The binary obstruction in the
companion applies to a single specified start, not the nine-start control.

## Four-worker time on the same costs

For each layer independently, two warm-ups precede 12 random permutations
of the four methods. Each measurement starts with costs and proposals
already available. The exact method constructs the metric, orders
vertices, factors the result and solves. The physical beam prepares
the local starts, removes aliases and searches. Repricing is outside the
timer. Sum layer times within each repetition before taking medians.

| Host and model | Exact (ms) | K = 4 | K = 16 | K = 64 |
|---|---:|---:|---:|---:|
| EPYC 7763, [TAESD3](taesd3/beam.json) | 1168.75 | 44.31 | 76.31 | 272.03 |
| Xeon 6975P-C, [TAEF1](taef1/beam.json) | 677.79 | 31.97 | 55.91 | 210.93 |

The beam is the faster option here when some strict misses are acceptable.
No elapsed times were collected for width 256. These times exclude model
execution, candidate generation, integer table creation and file writing.
The records do not measure image-quality changes.

## Reproduction

Run `python -B -S scripts/pbqp_beam_check.py` from the repository root or
check 15 of the [offline archive](../../../../../docs/verification-archives.md).
Both use only the standard library to recompute the statistics and test the
binary cost formula on all assignments for 7 through 14 vertices. They use
the stored gaps as inputs. To regenerate them, dispatch the linked workflow
at the pinned revision on GitHub-hosted Ubuntu runners. Compare table
hashes before comparing individual graphs. Compiler, processor and package
versions accompany each model record.
