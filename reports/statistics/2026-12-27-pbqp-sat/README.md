# Do equal-volume implications help another optimizer?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Derivation and full curves](../2026-12-27-pbqp-domains/README.md) ·
[Trial](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52112612518) ·
[Code](../../../scripts/pbqp_sat.py) · [Workflow](../../../.github/workflows/pavt-sat.yml).

**Decision.** The exchange implications help a separate Boolean solver
even without grouping masks. Keep this as an independent control of
the reduction, with no cross-language speedup claim.

OR-Tools CP-SAT 9.15.6755 solves the same rounded integer objective with
one Boolean per input and a Boolean z per nonzero product. Enforce
z implies both inputs and both inputs together imply z. A single
equality imposes the A4 volume. The second version also enforces
the strict exchange implications computed directly from site costs.
No table or solution from the specialized method enters either model.
Only after a solution is returned is its recomputed cost compared with
the complete reference curve. Tied solutions may differ.

Select both endpoints and five approximately evenly spaced interior
budgets before execution. Use one worker, seed 708, deterministic limit
0.25 and wall limit two seconds per solve. Shuffle the paired jobs with
seed 1601. Discard one warm-up round and keep seven. Every solver call
certified the reference optimum on all seven budgets for both models.
These are repeated runs of 14 problems, not 196 independent samples.

| Budget | TAESD plain | TAESD filtered | TAESDXL plain | TAESDXL filtered |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 64 | 1092 | 330 | 1092 | 251 |
| 127 | 8987 | 1159 | 9063 | 455 |
| 190 | 8558 | 938 | 5196 | 680 |
| 254 | 7616 | 919 | 13483 | 691 |
| 317 | 7637 | 573 | 7655 | 539 |
| 381 | 0 | 0 | 0 | 0 |

Cells are median CP-SAT branch counts. Adding 90 and 92 implications
reduces the sum of median build-plus-solve times over the seven budgets
from 674.2 to 231.9 ms and from 829.8 to 219.7 ms, respectively.
The filter is recomputed for each solve. Both timings exclude imports,
calibration, input parsing and answer verification. These single-budget
jobs do not share the work of the native all-budget implementation.

[TAESD](taesd.json) · [TAESDXL](taesdxl.json) · [CPU](cpu.txt) ·
[Dependencies](environment.txt). Revision
`1c95e9979f5757582ea427cf0455505e001cc19b`. Files contain all implications,
selected sites, scores, bounds, trial order, construction time, solver
time, branch counts and statuses.

## Frozen transfer inputs

[Capture code](../../../scripts/pbqp_capture.py) ·
[Workflow](../../../.github/workflows/pavt-capture.yml) ·
[Run 52112995878](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52112995878)
at `482b722a3720b758a191d02fd23050b012a224fa`.

The original two objectives are small and have identical site sizes.
Before selecting a different algorithm, measure how many options
survive on four additional pretrained checkpoints. Only the checkpoints
change, keeping the eight calibration images and 128-pixel crops.
An A8 baseline and two substitutions per site give A4 and A6 columns.
The mean Gram matrix in each [capture](capture/) stores the baseline
residual followed by the A4 differences in forward order and then the
A6 differences. The NPZ files hold the eight individual Grams under
`grams`. Volumes are input element counts divided by their greatest
common divisor. TAEQI2_1 receives an opaque alpha channel and the
error includes all four channels. TAESANA has six spatial groups.
Each input corresponds to one residual-branch convolution.

| Model | Sites | Relative volume weights | A4/A8 masks after conditional filtering | Capture seconds |
|---|---:|---|---|---:|
| TAESD3 | 30 | 1,4,16,64 | 20,16,10,4 | 45.5 |
| TAEF1 | 30 | 1,4,16,64 | 32,13,16,4 | 42.1 |
| TAEQI2_1 | 30 | 1,2,4,16 | 28,17,13,4 | 13.1 |
| TAESANA | 48 | 1,2,4,16,64,256 | 257,68,22,47,12,4 | 74.3 |

Time includes decoder evaluation and Gram construction after the
input encoding and floating reference are available. These costs
matter for application use. The solver receives these tables offline.
The six-group case leaves hundreds of millions of combinations and
invalidates a blanket recommendation to traverse all surviving tuples.
These are additional graphs for testing the search method. They do
not independently establish reconstruction quality on new images.
