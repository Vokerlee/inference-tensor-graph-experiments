# Can a decoder reuse parts of different feedback orders?

[Rank intervention](../2026-12-27-pbqp-order/README.md) ·
[Fixed codes](../2026-12-27-pbqp-alphabet/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Recombining nine proposals at a common scale helped TAEF1 on both
measures. On TAESD3 it improved fidelity to FP32 relative to the
original order, but the simpler descent rule did better on that
criterion. Exact minimization at each layer does not ensure the
closest image. The search in this first implementation dominates
the cost of fitting the files.

## Why this follows from the rank intervention

Rotating the order had moved the concentration of four-bit upgrades
to the new last position. Retain all nine cyclic orders as candidates
while keeping the file unchanged. Each proposal uses the same
magnitude budget of eight, the same step per spatial position,
and triangular feedback in its own order. Undo the rotation after
the solve. Each of the nine physical positions now has nine proposed
vectors of 64 integers. Store the selected integers using the original
twelve bits per quartet. The reader needs neither an order index nor
a change of dispatch.

For one output channel let w be proposal zero. For tap i, let dᵢ(a) be
the change from using proposal a only there. Let H and f be the
Gram matrix and half-gradient of the layer error at w, as in the
[binary switch experiment](../2026-12-27-pbqp-taps/README.md).
The costs of changing the tap and of combining two changes are

    cᵢ(a) = 2 fᵀdᵢ(a) + dᵢ(a)ᵀH dᵢ(a)
    Cᵢⱼ(a,b) = 2 dᵢ(a)ᵀH dⱼ(b).

The alternatives span up to 9⁹ assignments per output channel.
Round each cost to the nearest multiple of 10⁻¹². Each assignment
adds 9 unary and 36 pair costs. The rounding error is at most
22.5 × 10⁻¹² per assignment in exact rounding arithmetic.

## Controls

Each method fits a whole decoder on the same eight OpenCV images
and advances its own calibration outputs. No weights are retrained.

- **Original** uses the stored order.
- **Intact** picks the lowest-cost whole proposal for each row.
- **Descent** starts from each of the nine proposals, visits positions
  in raster order and accepts strict improvements until stable.
  Keep the best endpoint.
- **Exact** starts with this incumbent. Project row and column minima
  of each pair onto its endpoints. This leaves nonnegative residuals.
  During depth-first search, fold every edge to an assigned position
  into the remaining unary costs. Dropping the unfixed pair residuals
  gives a lower bound. Stop a branch when it cannot improve the
  incumbent. Equal costs keep the first solution.

The optimum concerns only the integer table on these proposals.
The script checks every selected cost against an actual convolution,
rescores every returned assignment from the original tables, and
enumerates all 3⁹ choices on one row per layer restricted to the
first three orders. The three multi-order trajectories compute all
three solvers for diagnosis, so their total times cannot be used to
compare solver overhead.

## Reused 200 BSDS500 test images

All files have 524,108 bytes. Decode each reloaded file with oneDNN
and one CPU thread on Xeon 6975P-C. MSE is multiplied by one million.
FP32 denotes the corresponding uncompressed reconstruction.

| Rule | TAESD3 photo | TAESD3 FP32 | TAEF1 photo | TAEF1 FP32 |
|---|---:|---:|---:|---:|
| Original | 2625.6 | 827.6 | 2976.8 | 2154.3 |
| Intact | 2629.4 | 785.3 | 2879.8 | 2030.1 |
| Descent | 2645.1 | 774.3 | 2926.3 | 2083.1 |
| Exact | 2632.3 | 789.2 | 2846.3 | 1988.7 |

For TAEF1 the exact solution reduced mean photo error by 4.38% relative
to the original (paired 95% interval 3.90–4.89%), by 1.16% against
intact (0.53–1.80%) and by 2.73% against descent (2.24–3.24%).
For TAESD3 photo error rose 0.26% against the original (interval
−0.10 to 0.61%). Relative to descent, FP32 error rose 1.92%
(1.33–2.50%). The image-level comparisons condition on one file
per rule. These test photos were used in earlier experiments.

## Where does the work go?

On the exact trajectory, compare all solvers at identical layer
inputs and grids. Summed times below are single-run diagnostics in
seconds at four threads. Proposals include subprocess costs.
The search call includes the intact and descent controls.
An inspected prefix is a call of the recursive procedure.

| Decoder | Strictly better than intact / descent out of 2,112 | Prefixes | Proposals | Tables | Search |
|---|---:|---:|---:|---:|---:|
| TAESD3 | 681 / 259 | 5,928,897,918 | 8.80 | 0.25 | 61.52 |
| TAEF1 | 583 / 224 | 5,578,207,444 | 8.58 | 0.24 | 57.51 |

The local advantage over descent was small. For TAEF1, averaging
the relative reduction over layers with equal layer weight, intact
saved 3.75% of the original-order loss, descent 3.88% and exact
3.93%. These diagnostics do not explain all of the final image gap.

## Replay data

The compressed arrays contain one fixed row per layer and method,
selected by zero-based index 23 times the layer index modulo 64.
Each record has 2,997 signed integer costs followed by the three
solutions (cost and nine indices each) and visited prefix count.
Unary entries use tap then label order. Edges use increasing
endpoint pairs and row-major label order. No weights or activations
are required to replay this sample. The complete files are regenerated
from the pinned inputs in the workflow.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52150988396) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/dda66108767fc71091b4e232ea8b24a718882535/.github/workflows/pavt-rotations.yml) ·
[Builder](../../../scripts/pbqp_recombine.py) · [Search](../../../scripts/pbqp_recombine.cpp) ·
[TAESD3 tables](taesd3/probes.npz), [fits](taesd3/fits.json) and [images](taesd3/test.json) ·
[TAEF1 tables](taef1/probes.npz), [fits](taef1/fits.json) and [images](taef1/test.json).
