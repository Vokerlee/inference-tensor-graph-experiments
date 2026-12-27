# An exact return can still select the wrong numerical target

[Fixed predictions](https://github.com/Vokerlee/tensor-inference-experiments/blob/9299b7565322c4fbb7d94e45a8fc942db4b03403/data/score-phase-20261227/README.md) ·
[Packet and probes](../../../scripts/score_packet.py) · [Receiver replay](../../../scripts/score_phase_audit.py) ·
[Results](score-phase.json) · [CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52046767765)

**Decision.** Keep the exact return bound. Do not select final-maximum
integer rounding on that basis. At both resolutions a local integer
reference with exponential block rescaling gives a smaller aggregate
output error. Its rescaling work is additional.

## Exact controls

Use c(g) = round-to-nearest-even of 127 times two raised to −g/8
for nonnegative integer gap g. An eighth-power integer inequality
sets the table independently of floating exponentials. With the
maximum given, one possible increment and an arbitrary increment,
the response alphabets have 40, 48 and 65 symbols respectively.
Enumerating every horizon from zero through 64 verifies the
run-length count and 259,612 pair and tie-rule distinctions.

For 32 synthetic 128-key packets, store five clipped gaps per low
31 bits and five signed 21-bit maxima across the high bits. A
radix-64 long division by 65 agreed with integer division.
All 1,351,680 comparisons after advances zero through 65 passed.
Reversing one payload bit and one header bit independently changed
the corresponding decode in all 32 cases each. These are test
mutations, not an error-detecting format.

A sign-vector key construction gives 63 queries with exactly
64 private live gaps each, using seven coordinates. The 256
selected extreme-value probes met the ternary thresholds and
moved by one integer numerator unit at the changed coordinate.
The gap histogram matched direct final normalization in 64
constructed streams. Rescaling sums of previously rounded
terms instead changed the answer in all 64. This is a distinction
between operators, not a discrepancy with real online softmax.

## Receiver comparison

The [earlier mass study](../2026-12-04-attention-mass-transfer/README.md)
provides the original P and V. Here the row maximum is delayed,
as motivated by the [score transfer estimate](../2026-12-27-sd15-grouped/README.md).
The two records concern different networks. Use all 288 sampled
rows at each of 256 and 512 pixels, with 261 and 1,029 keys
respectively and 64-component values. They are two views of one
DINOv3 input. Reconstruct synthetic scores by rounding eight times
log2 of the normalized stored probabilities plus the listed
offset. The original additive logit constant is unavailable.
The head is wider than the 40-coordinate packet example.
Only the numerical response transfers.

Aggregate errors are percentages of the Frobenius norm of the
reference output P times V at the same resolution. Normalize P
in float64. Every alternative uses the same V and renormalizes
the resulting weights. No quality threshold is inferred.

| Weight rule | 256, zero | 256, half | 512, zero | 512, half |
|---|---:|---:|---:|---:|
| Synthetic score grid only | 0.166 | 0.173 | 0.158 | 0.142 |
| Original probabilities relative to peak, 127 levels above zero | 0.600 | 0.600 | 1.837 | 1.837 |
| Same direct control, 255 above zero | 0.317 | 0.317 | 0.943 | 0.943 |
| Final row maximum on grid, integer target | 0.642 | 0.651 | 1.941 | 1.920 |
| Running maximum, rescale earlier rounded contributions | 0.629 | 0.635 | 1.926 | 1.899 |
| Independent 128-key maxima and exact scale alignment | 0.375 | 0.382 | 0.393 | 0.379 |
| Floating exponential on the same live packet gaps | 0.414 | 0.421 | 0.437 | 0.420 |

Local integer weights use the same gap table, multiplied by
the exponential of the difference of the block and global
maxima in grid units. The floating packet control keeps the
same expiration at local gap 64 but uses an exponential on
every surviving entry. A running maximum uses the maximum
through each new block. Local and running rescalings are not
emulated integer datapaths.

Relative to the same reference norm, the perturbation from
rounding after the grid alone was 0.622%, 0.625%, 1.933% and
1.918%. This exceeded the grid error in all four cohorts.
The floating packet control also improved on the target at both
resolutions at zero offset. These were the fixed comparisons.
On the 512 zero-offset case the worst discarded probability
mass was 53.2% for the target. An aggregate error is not a
per-row guarantee. See the JSON for row norms and variation.

## Scope and replay

No model was run and no layer outputs were propagated through
the remaining graph. A new accuracy decision requires the actual
scale alignment, exposure to future values and the cost of the
integer or floating decoder. Neither these synthetic probes nor
archived probabilities determine port throughput.

Use Python 3.12.16 and the NumPy version in
[requirements](../../../requirements.txt). From the root run
`python -B scripts/score_phase_audit.py` and compare
`score-phase.json` with the archived result. Use the thread
settings in the [workflow](../../../.github/workflows/score-phase.yml).
Input digests are included. Floating reductions can vary across
machines. The integer tests require exact equality.
