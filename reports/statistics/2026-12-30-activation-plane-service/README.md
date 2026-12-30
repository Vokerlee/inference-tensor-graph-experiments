# Which U4 scale survives a shared decoder line?

**Decision.** Use native U4 plus a flag as the simple exact reference
for a common window scale. The per-layer selector passes both held-out
comparisons but buys only 0.20% and 0.24% over that layout. Nothing here
establishes that a second format pays for itself. The stronger alternative
on reconstruction fidelity uses one scale per spatial site. It needs
alignment within a product sum and changes the arithmetic contract.

## What was held fixed

[Decisions before the run](../../../data/activation-plane-service-20261230/README.md)
and [executable](../../../scripts/activation_plane_service.py).
For each checkpoint use eight fixed OpenCV images for layout selection
only, then ten others. Fit 128 by 128 RGB crops in [0,1] and encode once.
Replace the second and third 3 by 3 convolutions of each of ten residual
decoder blocks. Only their nonnegative activation inputs change. Use
identical FP32 weights, unfolded FP32 matrix products and clipped RGB
outputs. Each mode receives its own evolving activations.

## Fidelity at the output

Mean squared RGB difference over the ten held-out images, in units of
**0.001**. The first pair compares each result to the FP32 decode on
the same latent. The second compares to the source photograph or graphic.

| Activation step and rule | TAESD vs FP32 | TAESDXL vs FP32 | TAESD vs source | TAESDXL vs source |
|---|---:|---:|---:|---:|
| Unchanged FP32 | 0 | 0 | 6.2430 | 7.0361 |
| One dyadic step per input tensor | 1.3048 | 2.0726 | 6.5591 | 7.2649 |
| Tensor peak divided by 15 | 0.7356 | 1.1958 | 6.3872 | 7.1783 |
| U4 per site then round again per window | 0.6020 | 1.1364 | 6.4055 | 7.1909 |
| Direct U4 per window | 0.4457 | 0.8785 | 6.3244 | 7.1025 |
| U4 per site, no second rounding | 0.2599 | 0.5665 | 6.3049 | 7.0905 |

A site contains 64 channels. A window combines nine sites. Except for
the explicit peak/15 control, take the smallest power-of-two step
covering the maximum with codes 0 through 15. Use nearest-even rounding.
On every held-out image the direct window rule beats both global
controls and repeated rounding against the FP32 decoder, and loses
to the site rule. Against the source, the direct window rule loses
to peak/15 on three inputs in each checkpoint and to repeated rounding
on one and three respectively. A scale decision aimed at reproducing
the deployed model is distinct from improving the reconstruction itself.

On direct-window activations, rounding twice changes 10,768,045 and
9,873,165 of 374,538,240 patch operands per checkpoint, including
padding in the denominator. This counts repeated uses. Neither
five-bit record has any mismatch on any image including calibration.
The paired operand audit uses a common input. The output comparison
runs separate complete decodes.

## What a read serves

For a value t in site steps, store either its rounded code n and
one side bit or a boundary index from 0 to 30. The side bit selects
between 2n−1 and 2n, saturating at zero and accounting for ties.
At shift d, right shift the index by d, add one and halve with
truncation. Shifts of five or more need no payload. At a fine-only
read, native uses four planes, index five. At a mixed read both use
five. At a coarse-only read with minimum live shift d, native uses
five and index uses 5−d. The index masks nest.

The new row bypasses the line store. Issue one read per stored site
in each of the two older rows when present, including the bottom
flush. Merge demands of up to three horizontal neighbours before
selecting planes. Assume separately enabled 64-bit planes and that
the tag path runs ahead far enough to see the last neighbour's
window, two columns beyond the stored site. Charge one byte of tag
per read and write, every site write and all enabled read planes.
A site of all zeros uses exponent −120. No special zero-site skip
is assumed. The counts omit the extra pipeline registers, port timing,
logic, products and partial-sum alignment.

| Line policy | TAESD bits over ten images | TAESDXL bits over ten images |
|---|---:|---:|
| Read all five planes | 636,792,320 | 636,792,320 |
| Omit guaranteed-zero requests | 636,790,080 | 636,781,440 |
| Native plus flag | 599,456,064 | 599,307,136 |
| Index | 606,187,264 | 607,434,368 |
| Per-layer choice including 20 control bits/image | 598,238,984 | 597,843,912 |
| Four-bit replay with repeated rounding on the same trace | 512,538,368 | 512,531,456 |

The selector beats both fixed layouts on eight of ten TAESD images
and all ten TAESDXL images. The cheaper four-bit replay cannot promise
the same arithmetic. This is a line-store comparison under ideal plane
enables, not a measured energy or latency gain. Two related checkpoints
and ten shared held-out inputs cannot support a population inference.

## Reproduction

Run the [pinned recipe](../../../.github/workflows/activation-plane-service.yml)
at [e29d3a456467](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/e29d3a4564675436407ceed866d500547df56c6d)
with assertions enabled. [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52818073855)
· [CPU](cpu.txt) · [packages](environment.txt) · [input digests](inputs.json).
[TAESD](taesd.json) and [TAESDXL](taesdxl.json) contain the case records,
layer selections, paired losses and line counts. Sum each traffic column
of `summary.held_out` and use the mean losses in `summary.fp32` and
`summary.source`. Each layer's seven groups are fine only, mixed,
coarse only by minimum shift 1 through 4, and silent. The counts
include writes even on the final row.

| Record | SHA-256 |
|---|---|
| TAESD | `b21af5ebf10bd8c7c92b17150a7a429fa2faa520d8b22a9fb16ca9db70be89a9` |
| TAESDXL | `676985724ab3dade9902ee902fbad80fbfd4efa748797a3b131fe88391b23607` |
