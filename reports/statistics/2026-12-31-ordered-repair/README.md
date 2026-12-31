# Issuing exact four-bit projections on a narrow matrix path

[Decision fixed before observation](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/e27b802eab8f8f3e1161ad3b13397afd0518c33b/data/ordered-repair-20261231/README.md) · [Hosted CPU check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52866716920) · [Checker](../../../scripts/ordered_repair.py) · [TAESD](taesd.json) · [TAESDXL](taesdxl.json)

## Decision

Keep the simple queue rule as the reference **when the matrix
operand is two bits wide and a separate column path is available**.
All ten images per decoder favor the rule even after charging it
two extra ticks for every tap and tile. It saves 16.10% and 16.13%
of the specified schedules for the selected convolutions. This is
a comparison of issue models, not measured inference speed.

The second prediction fails. Knowing the whole tile **and** lifting
the limit of four pending ticks can save more than two ticks per
tap on average on both checkpoints. With the original limit fixed,
even the exact optimum saves only 1.31 and 1.30. At two extra ticks
per tap a predictor alone cannot pay for itself under this model.
The remaining gap is not automatically recoverable by a larger
queue without knowing future jobs.

## Same receiver and different schedules

Reuse the [window rounding and held-out inputs](../2026-12-30-activation-plane-service/README.md).
The layer weights now have symmetric W4 codes. The 20 convolutions
operate on newly computed activations, not the earlier FP32 trace.
Use the same direct U4 rounding of each 3 by 3 receptive field.
The decoder runs on 128 by 128 crops, with one latent per image.
No labels from the eight earlier calibration images are used.
These are related decoders on the same images, not independent
samples of all generative models.

For a site vector write x = a + 4b, with both digits in 0 through
3. If all entries are zero, bypass the matrix. If a single shifted
digit suffices, use one issue. Otherwise choose the cheaper of a
and b by column service for possible offload. Apply its shift to
the partial product. A bank supplies one W4 column of 64 weights
per tick. Channel modulo four fixes the bank. The largest of the
four nonzero counts is the correction time. The other digit
always uses the matrix first. This is an implicit patch schedule.
A transform sharing products across windows with different scales
would need a separate equivalence check.

For each tap of 64 consecutive windows, use one matrix stream in
raster order. A repair can start only after the first product.
At the decision point let w be the remaining work and e be the
correction length. Send to the side if max(0, w − 1) + e ≤ 4.
Otherwise issue the other digit on the matrix. Wait for all jobs
before changing the tap. The side can finish work while a later
panel is on the matrix. Each tile has nine such joins.

## Counts

Model ticks summed over ten images per column. There are 91,440
tap schedules and 5,852,160 site panels per checkpoint. The first
table excludes common costs and extra decision ticks.

| Path or bound | TAESD | TAESDXL |
|---|---:|---:|
| Single native U4 product per nonzero panel, different hardware | 5,741,537 | 5,741,419 |
| Matrix only, one or two U2 issues | 11,308,676 | 11,337,903 |
| Every second digit on the column path, unlimited queue | 13,720,716 | 13,930,126 |
| Better of those two U2 routes per tap and tile in hindsight | 10,993,888 | 11,082,910 |
| Only one-tick repairs on the side | 10,043,371 | 10,210,442 |
| Queue rule, four pending ticks | 7,875,751 | 7,945,302 |
| Optimal decisions, same four pending ticks | 7,756,103 | 7,826,807 |
| Optimal decisions, unlimited pending ticks | 7,501,444 | 7,571,762 |
| Lower bound with arbitrary panel order and no release delay | 7,429,795 | 7,502,003 |
| Unlimited optimum if any four columns can be read | 6,851,595 | 6,906,683 |
| Same queue choices with serialized matrix and column execution | 14,880,778 | 15,048,481 |

The fixed reference gets the better choice between all eligible
digits and none per tap and tile. It is not the best possible
static mapping or a compiler with per-panel input knowledge. The
local rule loses outright on 152 and 79 individual tap schedules
before setup charges. Sending every correction without counting
the queue is worse than dense. The extra private weight reads
and a second destination matter. A native U4 path wins outright
on issues. Its arithmetic cost was not equated to that of U2.

| Added cost or total in ticks | TAESD | TAESDXL |
|---|---:|---:|
| Gather one panel per tick and load one 2 KiB tap per 64 panels | 6,583,680 | 6,583,680 |
| Scale and bias one vector after the nine taps | 650,240 | 650,240 |
| Additional decision charge on local rule alone | 182,880 | 182,880 |
| Total for better fixed route per tap | 18,227,808 | 18,316,830 |
| Total for local rule including charge | 15,292,551 | 15,362,102 |

The raw break-even extra cost over the uncharged rule is 34.10
and 34.31 ticks per tap and tile. From that rule the gap to full
information at the same queue is 119,648 and 118,495 ticks.
Lifting the limit after optimizing the decisions saves another
254,659 and 255,045 ticks. Removing bank conflicts after both
changes saves a further 649,849 and 665,079. These are successive
conditional differences, not independent benefits.

One 64-panel input tile occupies 2 KiB of U4 data before tags.
A separate banked copy of the active tap takes 2 KiB. The result
tile at 32 bits occupies 16 KiB. The model grants broadcast on
weight load, a queue for at most four pending ticks, concurrent
matrix and column accesses, a tagged result for each outstanding
repair and independent final updates. It excludes any extra clock
penalty for routing, other network layers and host overhead.
The serialized row removes execution overlap altogether. It does
not prove that every implementation with a single write port must
serialize both compute units.

## Verification and replay

The direct evaluator derives each step from unfolded patches.
The second evaluator pools the site exponents, decomposes digits,
performs a dense product for the first digit and accumulates the
other through explicit nonzero column indices. All **83,230,720**
integer sums agree. Their magnitudes are bounded by 60,480, so
the FP32 integer operations here are exact. Both complete outputs
match before clipping on all 20 decodes. Schedules regroup the
same integer terms. Their timings are evaluated separately, not
through a cycle simulator. The unmodified decoder remains a
different target. Per-image mean squared RGB differences after
clamping to [0,1] range from 0.00055 to 0.00391 and 0.00173 to
0.01471. Exact scheduling does not validate the choice of W4/U4
for all uses.

[Control counts](checks.json) cover every length-five sequence on
0, 1, 2, 4 and 5. Both exact calendar rules match direct enumeration
of routes, including waiting for the finite queue, on 3,125 inputs.
Two longer opposing sequences test the loss of local information.
Each image record contains layer counts, label histograms, label
digests, unclipped output digest and quality metric.

Use the [pinned recipe](../../../.github/workflows/ordered-repair.yml)
at commit `e27b802eab8f8f3e1161ad3b13397afd0518c33b`, including its sparse checkout,
or fetch the listed inputs and run `python -B scripts/ordered_repair.py`.
The checker verifies each file against the
[earlier manifest](../2026-12-30-activation-plane-service/inputs.json).
[Package versions](environment.txt) and [host](cpu.txt) describe the
verification runner only. Reopen for a changed interface, a true
consumer deadline or a competitor that can execute the same codes
with additional freedom.
