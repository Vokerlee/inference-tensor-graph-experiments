# Exact paired strips from the first weight to the last output bit

Can two disjoint requests sharing one filter complete sooner than the
matrix issue bound for two separate programs? Reuse the
[ordinary 257-tick path](../2026-12-30-inward-reductions/README.md)
with the same 128 by 128 arms and alternating weight contexts. The
[previous raster](../2026-12-30-shared-image/README.md) had overlapping
input, a skip, clipping and two output fields per issue. This test
changes the task to two independent horizontal strips of four outputs
each, an ordinary joined sum and an exact integer receiver. The two
elapsed counts cannot be compared as speed measurements.

## Decision

The prediction in the [checker](../../../scripts/strip_service.py)
sets a cold deadline of 163,840 modeled ticks for 8,192 pairs. The
schedule finishes in **154,843**, leaving 8,997 ticks. A full-width
output store alone would require 262,144 ticks. A 17-bit exact layout
uses 139,264 store ticks and can overlap computation. No rounding,
saturation or discarded output bits are allowed.

| Count | Unit | Meaning |
|---|---|---|
| 147,456 | 256-term matrix issues | 18 per pair, one returned sum per column |
| 1,152 | local weight panel visits | 18 per group of 128 pairs |
| 7,387 | ticks | Fixed cost above 18 per pair with no partial group |
| 3,712 | pairs | First complete-group count with 18N + 7,387 below 20N |
| 2,017,792 / 1,845,248 | bytes | Argument and result sides, each limited to 2 MiB |
| 56,164,352 | bytes | Independent inputs, transformed weights and exact outputs in 64 MiB |

The comparison imports a mathematical bound as an external decision
threshold. It assumes each separate strip needs at least ten issues
for the whole input domain, with integral linear activation features,
bounded transformed weights, a common spatial direction per issue
and no cross-request feature mixing. The verifier checks the schedule
against this threshold. It does not derive it. Literal direct mapping
would use five issues per output, 40 per pair. Adjacent spatial
retiling, nonlinear output decoding and reductions exploiting special
weights require separate comparisons.

## Arithmetic and control

Each strip reads three rows of six sites, 128 channels per site.
Inputs are integers of magnitude at most six. Taps are integers of
magnitude at most seven. One three by three filter bank with 128
outputs is shared by all requests. The eighteen transformed panels
are supplied in on-die memory. Their preparation from the original
weights is outside inference. The inputs are already quantized and
laid out by request. A conversion from a dense frame or a new
activation scale decision would have to be charged separately.

[Integer circuits](../../../scripts/strip_circuits.py) compare the
six-point transforms against direct convolution on all 36 by 9
scalar basis products for one channel. Bilinearity extends the
identities through summation over channels. Eight additional signed
endpoint cases replicate a channel 128 times. The worst prefix of
a matrix sum is bounded by 1,505,280 in magnitude. Three byte planes
therefore store the signed return exactly. Two full 32-bit groups
would exceed 2 MiB before temporary storage. The inverse uses signed
32-bit intermediate sums and yields a negated multiple of 24. After
shifting by three, four shift-adds implement multiplication by the
inverse of negative three modulo 2 to the power 17. All 96,769
integers in the final bound of ±48,384 are recovered exactly.

## Timetable

Tick zero begins loading the resident weight set. Reserve one
initial tick and 128 extra ticks around the 2,304 preload ticks.
The first two-site read begins at tick 2,433. All subsequent rows
in this table give offsets from the first raw read of a pair.
A new pair starts every 18 ticks.

| Offset | Operation | Allocation |
|---|---|---|
| 0–17 | Read 36 sites | 256 bytes per tick |
| 3–29 | Transform six rows | Four 128-element lanes rotate at three-tick intervals, 12 adds per row |
| 35–51 | Form two differences per point | One extra lane, 12 busy ticks, last difference ready before issue staging |
| 36–53 | Stage 18 operands | 256 bytes per tick into the local argument bank |
| 2,340 | Start a matrix group relative to its first pair | Panel-major, 128 pairs per panel |
| 2,597 | First matrix return relative to the first pair | 128 joined signed words per tick, retained in 24 bits |
| 4,901–4,918 | Gather by pair | 18 records from a completed bank |
| 4,919–4,936 | Recover both strips | Two 128-element lanes, each using 6 joins and 12 inverse operations |
| 4,937–4,952 | Divide exactly | Two lanes, four shifts with adds per output vector |
| 4,955–4,971 | Store 8 vectors | 16 low-bit records, then one record of high bits, 128 bytes each |

The two matrix offsets apply to groups. Pair order is restored at
gather. Each side alternates two banks of 2,304 records. The replay
moves identities through a delayed matrix queue, checks every read,
write and context change and rejects same-tick conflicts. The
numerical circuit and the access trace are separate checks. Model
assumptions include simultaneous source, sink and local weight ports,
aligned layouts, a single-tick dependent add with selected fixed
shifts, sufficient registers for simultaneous reads and one wide
broadcast to the two inverse lanes. The argument and result counts
include staging and control reserves. The fixed internal links of
the earlier matrix path are separate. Clock rate, area and energy
are unmeasured.

## Reproduce

From the repository root with Python 3.12.16 and assertions enabled,
no downloaded models or third-party packages are needed.

```sh
python -B scripts/strip_service.py
cmp strip-service.json reports/statistics/2026-12-30-strip-service/strip-service.json
```

[Hosted check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52772685898) ·
[Result and parent digest](strip-service.json) ·
[Parent timing](../2026-12-30-inward-reductions/inward-reductions.json)

Reopen for a different receiver, activation range or request
geometry. These data do not establish how often a model presents
this workload or that its quantized predictions are acceptable.
