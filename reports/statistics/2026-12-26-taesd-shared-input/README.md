# Which branch forces retention inside a residual block?

The shared input can carry information around all three quantized
convolutions. For the frozen exact TAESD block the previous 84 KiB
single-filter budget is impossible without repeated visits or other
storage. **The stronger prediction at 128 KiB was not certified.**
The derived lower bound is 95,318 bytes. It neither excludes nor
constructs a 128 KiB implementation.

## What changed

The [earlier test](../2026-12-26-taesd-receiver/README.md) allowed an
independent skip. Here a single X feeds the identity path and the
first convolution. The [frozen protocol](https://github.com/Vokerlee/tensor-inference-experiments/blob/e13b68ab0974bab610065a6b4e5573384f2513b0/data/taesd-shared-input-20261226/README.md)
selected the three kernels, arithmetic, input family, probes and two
budgets. The geometry and third kernel were known. The first two were
checked after the freeze. This is a dependency test within the same
decoder, not a second model transfer. The [earlier numerical contract](../../../data/taesd-receiver-20261226/README.md)
defines the rounding operations. The first layer accepts signed inputs
and the other two receive nonnegative activations.

Use an independent BF16 input site at each coordinate of a 1024 square,
with 64 lanes in [−8, 8]. The input need not arise from the preceding
upsampling and convolution. Only the exact post-addition, post-ReLU
BF16 block packet must be delivered. Include all state available to
future computations. No readable output or cost-free prepass is allowed.

## A bypass that preserves distinctions

Fix lane zero to 7/4. The other lanes take the 191 BF16 values strictly
between 1/8 and 3/8. All first-layer windows have step 1/4 and the
same in-grid digit vector. On every interior 7 by 7 dependency cone
the main branch therefore has the same response. Without the skip,
one output is possible on this family. With it, each lane independently
selects a rounded answer.

- [Cone check](shared.json). Of the 64 channels, 38 have multiple
  answers. Choosing one source representative per distinct answer
  gives log2 K = 250.178 bits per site. This is a cardinality
  calculation, not entropy estimated on natural data.
- For each axial offset at distance one through three, replace one
  input site with all 7/4 or all −7/4. All 24 probes preserve the
  first scale and have at least 24 output lanes that change for
  every allowed early word of that lane. No output packet can be
  delivered while any such axial position is unseen. Other unseen
  sites may be filled with early words.
- [Integer audit](audit.json). A separately ordered, demand-driven
  implementation reproduced all 25 pre-addition vectors and the
  response counts using dyadic integers. It shares the range reader.
  Both checks use the same coefficient payloads and constructed data.

The delay probes need not occur on the input incurring the storage
cost. Correctness on the alternative input forces a decision to wait
on the all-early input.

## Finite bounds, including data-dependent rereads

Vary the 1018 square of sites at distance at least three from the
edge and fix all others to the homogeneous early background. Each
interior output uniquely identifies its own early input representative.
Stop at first completion of three interior rows or three interior
columns. If rows finish first, at least 1018 − 2 columns are incomplete
and each has at least three seen vertices. Every run of seen vertices
in a mixed column contributes its length capped at three toward an
adjacent hole. Thus at least 3 × 1016 = 3048 earlier representatives
are still needed. The transposed case is identical. If both counts
reach three on the same visit, stop just before that visit once
its address has been selected. There are 1016 incomplete columns.
Each other column has three visited sites from the two completed
rows and the nearly finished row. The selected column itself has
1017 visited sites. Thus the same count holds in a tie.

Draw the representatives uniformly and independently. To encode
the image, send B fast bits at the stop and one K-ary symbol per
distinct interior source address queried in the suffix. Simulate
the deterministic suffix and use the delivered packets to recover
the other earlier pending values. The decoder knows which addresses
it has not supplied and which packets it has received. It supplies
remaining unknown words directly. The number of saved symbols
is at least 3048 minus the number of repeated visits. Hence
B + E[repeats] log2 K ≥ 3048 log2 K. The code need not distinguish
a new query from a replay. The one-pass minimum is 762,543 bits.

For raster first visits, stop after each of 339 successive groups of
three complete interior rows. Leave an unseen row below each group.
Every one of its 3054 sites has a pending answer. Condition on all
other input words. The fast state and subsequent replies for that
group determine it. Sum the expected deficits on the **same**
distribution. Each address belongs to only one group. This excludes
giving the compiler a different adversary for each summand.

| Working store | Extra visits required in the worst case, any order | Extra visits required, raster first visits |
|---|---:|---:|
| 84 KiB | at least 298 | at least 102,868 |
| 128 KiB | no positive bound | no positive bound |

These counts assume no auxiliary mutable store beyond B. They are
computed conservatively using an integer lower approximation to log2 K,
then checked with a finer denominator. The repeated visits can be
selected adaptively. No actual source replay is needed in the proof
when calculating the one-pass threshold.

## Compiler controls

[Common schedule](rings.json). Pull final outputs in raster order.
At each stage finish the required predecessor prefix first. Every
input site is used for the last time by the first convolution at
lag at most 2050, and by the skip at lag at most 3075. The same
2050 bound applies to each intermediate. The address checker
touches all 9,424,900 in-grid taps per stage, including the final
drain. Its verifier tags are outside the modeled device.

| Layout | Fast bytes | Extra input visits | First convolution bytes per tap in a direct scan |
|---|---:|---:|---:|
| Independent raw skip and three coded rings | 647,936 | 0 | 41 |
| Raw skip also serves convolution one, two coded rings | 563,712 | 0 | 128 |
| Three coded rings, X available again for the skip | 254,208 | 1,048,576 | 41 |

Each coded record has an exponent and 64 five-bit labels. The
first layer uses a signed digit with one extra rounding decision.
Later layers use an unsigned digit with one extra decision. Each
ring of 2051 records takes 329 lines. The raw skip uses 3076 records
of 128 bytes or 1538 lines. Reserve six shared 256-byte work lines
for a serialized execution. Never suspend a partly computed dot
while recursively filling a predecessor. The first input can be
read as BF16 directly and quantized at the window, with the choice
of scale computed by a separate pass if needed.

The raw shared ring eliminates 84,224 bytes but increases the payload
of a direct tap operand. These per-tap figures exclude repeated scans
to find the peak, horizontal reuse, cache behavior and line rounding
on access. They are neither minimum traffic nor cycle estimates.
The external skip assumes a persistent original source and charges
all its reads. The table gives feasible upper bounds, not a global
schedule optimum.

## Reproduction

Use Python 3.12.16 with the standard library from the repository root.
The [bounded CPU job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51990815231)
ran the following checks.

```sh
python -B scripts/check_taesd_shared.py --output shared.json
python -B scripts/audit_taesd_shared.py --certificate shared.json --output audit.json
python -B scripts/check_taesd_block_rings.py --output rings.json
```

The first two commands also take `--local /path/to/taesd_decoder.safetensors`.
The [workflow](../../../.github/workflows/taesd-shared.yml) includes
the previous receipt. Keep assertions enabled for the address check.
No inference quality, whole decoder latency or silicon throughput
was measured. The 128 KiB question needs a stronger argument or an
attaining program. Retain the failed frozen target even if a later
analysis changes that answer.
