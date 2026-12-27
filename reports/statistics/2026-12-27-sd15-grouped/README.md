# Grouping rows on a complete latent denoiser matrix graph

[Prediction before inspecting the tensor directory](https://github.com/Vokerlee/tensor-inference-experiments/blob/1c96a7ecb8812ce972ce2eb1edf665773443609a/data/sd15-grouped-rows-20261227/README.md) ·
[Shapes and source](../../../data/sd15-grouped-rows-20261227/README.md) ·
[CPU verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52044941146) ·
[All counts and sites](sd15-grouped.json)

**Decision.** Retain the five wide expansions and five joint QKV
projections as conditional compiler candidates. Their aggregate margin
is 237,980 slots relative to the 20,716,123-slot padded matrix ledger
(1.1488%). A dedicated denoiser-wide speedup claim is unwarranted.
With free transposition the margin is 217,500 of 18,037,163 slots.
No measured device time or model accuracy follows.

## Whole invocation

The [temporal pair screen](../2026-12-27-temporal-issue/README.md)
failed its cache and channel test. Here rows are independent
positions with settled integer codes and shared weights.
The [earlier projection](../2026-12-26-mobile-scale/README.md)
asked about the time before a scale is available. This test begins
after that decision. The static coding control is the all-return
case of [Short-Dot](https://arxiv.org/abs/1704.05181).

[Graph reader](../../../scripts/sd15_graph.py) ·
[Ledger](../../../scripts/sd15_row_ledger.py) ·
[Service model](../../../scripts/grouped_service.py) ·
[Integer check](../../../scripts/native_packet_check.py)

One 64 × 64 latent invocation of the SD 1.5 UNet with one 77-token
condition. The pinned directory has 859,520,964 parameters.
All 859,077,120 entries of its 282 matrix and convolution weights
appear exactly once in 234 products after same-source QKV and
KV grouping. Sixteen spatial transformer blocks supply 64 more
product groups of eight heads each. The 64, 32, 16, 8 spatial
sides change at the sampling operations. See the [model configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/f03de327dd89b501a01da37fc5240cf4fdba85a1/unet/config.json)
and [attention implementation](https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/attention.py).
This is a shape reconstruction, without the model payload.

| Contraction | Padded issues |
|---|---:|
| Spatial 3 × 3, unit stride | 6,518,912 |
| Spatial 3 × 3, stride two | 95,104 |
| Pointwise and linear image maps | 5,216,000 |
| Text projections | 45,045 |
| Timestep projections | 870 |
| Attention scores | 5,807,104 |
| Value contractions | 3,033,088 |

One issue accepts 256 byte lanes and returns 128 FP32 words.
The reference for M by P times P by N uses M times ceil(P/256)
times ceil(N/128) issues. Actual multiply-accumulates total
401,636,720,640. Count the dense direct convolution footprint,
including padding, and both attention products. Exclude vector
nodes, inference quality, other pipeline stages and device timing.
The numerator replaces only sites with a strictly positive margin.

## Exact packet and service contract

Each admitted activation row has an independent scale, with
signed codes of magnitude at most 63. Weights have magnitude
at most 127 and one scale per output channel. Complete the
integer dot product before applying either scale. Input and
weight scales may differ between rows or output channels.
Subgroups requiring distinct scales within one reduction
would need a different program.

Keep full ordinary 256-column panels until 256+r inputs remain.
Let H = 256/r be integral. In H rows use H disjoint r-column
groups of anchors, one per row, leaving r columns without anchors.
Issue the anchors once and subtract the anchor of each column
from the other rows in that column. Each private issue skips
its own r zero differences. Add the common sum back. Finish the
ordinary full panels independently. All admitted row counts
divide into complete groups.

The audit checks the coefficient of every weight on independent
row impulses, then 128 generated signed-weight columns per width
with fixed seeds. All 1,024 answers matched direct integer sums.
Omitting the common result changed all 1,024. Full-range signed
bytes can require a difference of 254. The safe fallback
uses ordinary products. The check does not evaluate network
quality after changing precision. The tested integer intermediate
bounds fit FP32 exact integers, including the 1,920-wide case.

The charged schedule has the following assumptions.

1. Begin with ordinary row-major codes in shared on-chip memory.
   Stage two groups alternately. During H times P divided by 128
   slots, read one group and emit the preceding group into local
   storage. Each group buffer is a fixed permutation store with
   simultaneous access to a private 128-byte slice and its anchors,
   plus up to 128 byte subtractions per slot. Charge one drain
   group per tile. Such access needs local wiring or replication.
   A single-read register array alone does not provide it.
2. Store packed vectors by phase as two contiguous 128-byte halves.
   A 256-bank byte stripe reads each completed vector once per output
   panel with one access per bank. Direct pointwise maps use no
   sliding window. Reserve two additional 256 × 128 byte weight
   buffers, even under serial loading. The externally prepared native
   row selections are duplicated in the shared store. Charge a full
   128-slot fill per phase at 256 bytes per slot, including repetition
   on another row tile. The overlap variant requires independent
   loading of the next slot buffer during computation.
3. Issue the common phase for every group, then one phase per
   private row index and finally the full panels. With a 1-read,
   1-write result memory, keep each common vector in the last
   private row's slot. Read it for each private result and overwrite
   on the last use. A 128-lane addition path sustains one vector
   per slot. Full panels update the same slots. The ledger prices
   sustained service without array fill or vector startup delays.
   Such delays must fit the remaining margin.
4. Peak storage for the 320-to-2560 schedule is 1,378,816 bytes
   for both inputs and staging, 2,097,152 for results and 46,530,560
   in shared memory for this layer's source, expanded weights and
   FP32 destination. The limits are respectively 2, 2 and 64 MiB.
   This is a layer residency condition. Other live tensors and
   off-chip fills need a separate reservation. There is no spare
   result row on this schedule.

## What survives stronger controls?

| Rows × input × output | Sites | Padded | Free orientation | Packed incl. preparation and serial fills |
|---|---:|---:|---:|---:|
| 4096 × 320 × 320 | 25 | 24,576 | 20,480 | 27,530 |
| 4096 × 320 × 960 | 5 | 65,536 | 61,440 | 56,330 |
| 4096 × 320 × 2560 | 5 | 163,840 | 163,840 | 125,450 |
| 1024 × 640 × 5120 | 5 | 122,880 | 122,880 | 128,010 |

Counts per site. The orientation control grants a free transpose
to each reference contraction even when its storage would be costly.
For 320-to-2560 the construction pays 10,250 preparation slots,
102,400 issues and 12,800 fill slots. The reference pays only
its issues. A common serialized FP32 output drain at 256 bytes
per slot adds 163,840 slots to either side. An asymmetric
additional 38,390 slots would erase the remaining margin.
With unit-rate split returns internally combined, two fragments
per crossing packet can attain the same product count without
widening. Sending both fragments through one shared return
without local combination instead costs as many packet
transfers as padding, recorded as split_spill.

The pure issue screen gives 4.2794% for 76 sites. Overlapping
fills leaves 2.0065% for 21. Charging all fills leaves ten
sites. Caching all text KV changes the last fraction from
1.1488% to 1.1513%. Stride-one F(2,3) replaces 36 spatial
products per channel and four positions by 16 transformed
ones in the wide sensitivity. In a separate exact mapping,
four input terms may sum to 252. Use two balanced byte digits.
Four endpoint filter coordinates take one digit and the
other twelve take two after clearing dyadic factors, giving
56 byte products. These two matrix-only denominators give
1.3552% and 0.9164% respectively. The digit mapping assumes
common scales over each transformed input tile and an exact
wide inverse. It is not a lower bound. Neither sensitivity
includes transform service. Implicit im2col here prices only
matrix occupancy and does not assume a conflict-free line buffer.

After the prediction, a free orientation check exposed an
important asymmetry. The score matrices still take 5,721,424
issues for at least 5,720,964 128-word returns if all scores
materialize. Value products fall from 3,033,088 to 1,026,048
issues with free transposition. The latter requires a different
operand order, possibly moving probabilities into the weight
path. It is not a schedule. Revisit only with a matched
normalization, memory and return contract.

## Replay

Python 3.12.16 and the standard library suffice. Run
`python -B scripts/sd15_row_ledger.py` from the repository root.
Compare the emitted file with [the archive](sd15-grouped.json).
The [CPU workflow](../../../.github/workflows/sd15-grouped.yml)
uses the pinned directory and no model download.
