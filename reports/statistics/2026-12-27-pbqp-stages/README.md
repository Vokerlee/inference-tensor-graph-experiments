# Activation decisions at fixed volume per resolution

[PBQP pilots](../2026-12-27-pbqp-applications/README.md) · [Frozen costs](../2026-12-27-pbqp-anchor/README.md) · [Comparison map](../../comparisons.md)

## Decision

The one-A4-per-block restriction matters. Removing it improves the measured
mean error of the selected plans on these two decoders. Independent site
selection in the larger domain beats the exact pairwise predictor on both.
Keep that control. A fast exact solver certifies the fitted cost alone.

## Matched intervention

[Program](../../../scripts/pbqp_stages.py) · [Costs](../../../scripts/pbqp_stage_costs.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52103744488) · [TAESD](taesd.json) · [TAESDXL](taesdxl.json)

Use the same eight calibration images, pretrained networks, signed first
input and unsigned subsequent inputs as the all-A8 anchor. Keep the 12
earlier evaluation images. These are development samples. The 30
convolution input tensors have 64 channels each. At each of the first
three resolutions choose any three of nine tensors for A4. At the final
resolution choose one of three. All others receive A8. Thus each stage
retains its total nominal activation bits and convolution count. This
does not determine peak memory, packed traffic or integer kernel speed.

Every original block plan is legal. The decision space increases from
3^10 = 59,049 to 84^3 × 3 = 1,778,112 plans. Form one PBQP vertex
per resolution, with a choice for each legal subset. For Gram matrix G
and a binary selection vector v with zero in the anchor slot, the unary
cost is vᵀGv + 2(Gv)₀. Two such vectors v and w incur 2vᵀGw. Add
G₀₀ once for the prediction. This regrouping is exact for the predictor.

| Mean RGB MSE on 12 images, multiplied by 10⁶ | TAESD | TAESDXL |
|---|---:|---:|
| Original independent block | 466.06 | 715.18 |
| Original exact block | 471.83 | 715.18 |
| Original direct block | 476.25 | 715.74 |
| Independent site within resolution | 362.81 | 624.86 |
| Independent group including internal terms | 386.87 | 615.64 |
| Group descent | 375.71 | 640.89 |
| Exact group | 375.71 | 640.89 |
| Direct equal-resolution swaps | 365.62 | 624.86 |

The direct control starts from site selection and accepts the first
strictly improving exchange for each selected index on one ordered pass.
It used 53 and 57 distinct calibration evaluations beyond the frozen
data source. This control has extra calibration access. All quality
comparisons use the same host run. On that host each original plan
matches the original hook implementation exactly. Across hosts, the
largest per-image MSE change in replay is 0.00008601. The first cross-host
comparison failed a 1e-5 relative tolerance. Keep paired comparisons on
the same execution path. The earlier capture provides the cost model.

## Exact search cost

[Host driver](../../../scripts/pbqp_stage_timing.cpp) · [Cross-check](../../../scripts/pbqp_stage_timing.py) · [Build](../../../.github/workflows/pavt-exact.yml) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52104093112) · [Raw timings](timings.json)

Combine the first and fourth choices into x. Denote the other choices
by y and z. The objective is P(x)+L(x,y)+R(x,z)+D(y,z). The
[host search](https://github.com/Vokerlee/tensor-inference-engine/blob/3a5c2b0f19f9611a9619b474e2348d8d5e3d4eef/docs/triangle-search.md)
uses row and column minima to screen entire fibers of z. Each of the
ten integer terms is rounded independently at scale 10^12. The absolute
error for a plan is at most 5 × 10⁻¹² relative to the supplied ten
floating terms in exact summation. Exhaustive floating and integer
enumeration select the same plans here. All C++ methods match the
integer score and assignment. Ties in other inputs need explicit rules.

| Median μs per solve, AMD EPYC 9V74 | TAESD | TAESDXL |
|---|---:|---:|
| Single-thread vectorizable full scan | 217.97 | 216.01 |
| Prepare and solve, one thread | 135.33 | 133.74 |
| Prepare and solve, two threads | 245.72 | 242.82 |
| Prepare and solve, four threads | 159.38 | 157.38 |
| Prepared inputs only, one thread | 33.08 | 32.39 |
| Prepared inputs only, two threads | 31.30 | 29.86 |
| Prepared inputs only, four threads | 24.31 | 22.66 |

The single-worker search visits 72 and 79 of 21,168 rows. Independent
workers lose shared pruning. Preparation includes checking, filling
prefix and pair tables, computing offsets and allocation. Input PBQP
generation is common and excluded. Ready timings omit preparation and
are diagnostic. One session, three warmup rounds and 31 shuffled rounds
of eight calls per method. The paired median ratio intervals in the
JSON are 2.5% and 97.5% bootstrap quantiles over rounds (5,000 resamples).
For the single-worker complete path both intervals include one. Two
workers can lose to scanning. Speed comparisons against parallel scanning
and elimination remain open. No accelerator was timed.

## Replay

Run the [stage workflow](../../../.github/workflows/pavt-stages.yml)
and then the host build linked above. Preserve per-plan image errors,
inputs, seeds, compiler, host, per-round method order and per-worker
costs. Reopen for a method that avoids materializing repeated terms or
for an independent application with better prediction of measured error.
