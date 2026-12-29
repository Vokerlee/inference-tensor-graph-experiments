# Reconstruct the bound where it is consumed

[Export controls](../README.md) · [Tolerance](../tolerance/README.md) · [Worker implementation](../../../../scripts/pbqp_compact.cpp) · [Run the solver](../../../../docs/pbqp-fitting.md)

## When this matters

Use this route if a producer already knows the PBQP tables and the
within-tap Gram blocks. Keep the 2,997 integer costs and 324 additional
integers per filter instead of shipping a dense 72 by 72 factor and a
72-entry vector to the worker. A worker reconstructs its guide, chooses
the vertex order and solves the same rounded graph. The claim concerns
preparation and solution together. Time the entire exporter before
deciding whether the change is worth implementing.

The payload stores twice the upper triangular inner products of eight
differences per tap, rounded to the cost lattice. Cross-tap inner
products come from edge entries. Subtract the squared length from the
unary entry and halve to recover a linear term. Reconstructed quantities
are approximate. The search recomputes the signed residual of the
integer guide against the original discrete costs. A different guide can
change work and tie handling. The implementation rejects an unsupported
range rather than using an invalid certificate.

## Comparisons

Four jobs use two decoder checkpoints and both directions of an eight
versus eight image split. Each job warms up all six methods, then executes
12 complete rounds in pseudorandom order. The output files each contain
524,108 bytes. Calibration follows the chosen solution at every layer.
The untimed audit recomputes an exact oracle on each method's own inputs.
Reloading and checking the selected files is outside the export timer.

| Key | Method |
|---|---|
| original | Separate guide construction and four-worker exact search |
| compact1, compact4 | Reconstruct on one or four workers with the same tie convention |
| pair | Descent with changes to two taps |
| bounded | Four-worker exact search with an incumbent threshold |
| onepercent | Same threshold search with relative tolerance 1/100 |

The compact modes reproduce the original file, assignments and decoded
outputs in each job. Matching rounded objectives alone would not ensure
the same files. In all jobs the compact four-worker graph stage was faster
than the original stage in every paired round. The graph stage includes
preparation of its extra inputs and the call on all 64 filters at each
of 33 layers. The complete timer also includes calibration statistics,
proposals, table construction, local loss checks and file writing.

Use `phases.json` only for diagnosis. Its three instrumented exports per
fit ran on separate hosts. The residual category includes all unassigned
time, including dense reference calculations and direct output checks.
Do not subtract a stage from a measurement on another host. Compiler,
CPU and environment files carry the corresponding fit index or the
suffix `phases`. Hash comparisons across hosts are reported separately.

## Reproduction

From the repository or extracted archive run

    python -B -S scripts/pbqp_compact_check.py

Check 30 verifies hashes, objectives, certificates, splits and paired
ratios. Each ratio is the median of the 12 control times divided by the
respective candidate times. Win counts use strict inequalities. This
replays recorded measurements without model downloads. Fresh capture
uses the pinned [complete export](../../../../.github/workflows/pbqp-compact.yml)
and [diagnostic](../../../../.github/workflows/pbqp-export-phases.yml) workflows.

## Minimum changes to an incumbent layer

[Capture](../../../../.github/workflows/pbqp-retain.yml) ·
[Run 52435244808](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52435244808) ·
[Real-layer example](../../../../docs/pbqp-fitting.md#keep-admissible-filters)

Each `retain-I.json` contains 33 layer inputs on the path generated
by pair descent. Fitting photos and the tap menus are fixed at each
layer. No repair affects a later calibration input in this diagnostic.
Each channel row lists the initial total cost, exact minimum, certified
lower bound, retained or replacement cost and number of changed proposal
indices. All costs include the reference loss in integer units.
The layer digest covers the PBQP tables. CPU, toolchain and environment
records carry suffix `retain-I`.

For the four captures, exact optimality requires changing 327 of 8,448
filters. A one-percent tolerance requires 54. This experiment is a
new capture. Compare with the timing runs using the graph digests from
`python -B -S scripts/pbqp_retain_check.py` (check 32). Use counts only
for their own input graphs. There is no new timing comparison.

For the first affected layer in TAEF1 fit 0, [layer.npz](taef1/layer.npz)
and [answer.json](taef1/answer.json) allow a separate integer check of
each retained assignment and each mandatory change. Run
`python -B scripts/pbqp_retain_test.py` with NumPy and g++ to exercise the
equality boundary, a rejected unnecessary edit and one versus four workers.

### Reusing a replacement list after refitting

Check 33 compares three groups of four pair-descent exports. Index 0
denotes the timed export audit, 1 the minimum-change diagnostic above
and 2 its [independent repeat](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52435929146)
with files named `repeat-I.json`. All three use the same fitting images
for each checkpoint and split. Each solves against its own activations.
The unit compared across captures is (decoder, split, layer, channel).
A hit says only that the channel needs a change on both inputs. The
new coefficients still require a decision on the new graph.

Run `python -B -S scripts/pbqp_refit_stability.py` to see which lists
carry over, including a test of reserving all channels affected in
either of the two remaining captures. Record the graph and its
reference offset with the result. Reconstructing the graphs by running
the network again can change the integer costs. The host metadata
do not isolate the cause of these changes.
