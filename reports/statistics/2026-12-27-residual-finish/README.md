# A cold finish bound at the residual output

[Fixed test](https://github.com/Vokerlee/tensor-inference-experiments/blob/c032ebb01a19acc28de388640c260bbecb0e532b/data/residual-finish-20261227/README.md) ·
[Checker](../../../scripts/verify_residual_finish.py) ·
[Counts](residual-finish.json)

The test joins the [receiver criterion](../2026-12-27-tied-receiver/README.md),
[trained tap ranks](../2026-12-27-dense-operands/README.md)
and [paired machine](../2026-12-27-paired-spatial/README.md).
The workload is a constructed integer residual graph over
independent patches with the same ten eligible weight banks.
It is not a trace of either original decoder. All inputs are
coded and transformed weights are stored on die at entry.

## What the lower bound compares

One ordinary issue delivers one sum per output channel in
a common spatial direction, with at most two scalar linear
features per input channel. Features can mix patches. The
direction may mix all output positions but cannot change
across output channels except by scalar gain. There is no
other path from the patch to the affine result except the
fixed residual. Exact final codes force exact affine rows
on this domain. Restrict to the input channel where the
filters span nine taps. A right inverse across outputs
recovers its entire matrix of translated windows. Each
ordinary issue then contributes at most two dimensions
along a single direction.

For t independent patches remove t directions independent
on the first output slots. For a window matrix lost by
this projection each tap column is determined by these t
slots. Advancing a tap by one reads the required slots
from the preceding full column. Thus at most t out of 16t
input dimensions are lost. Remaining issues must supply
15t dimensions. The lower bound is t + ceil(15t/2).
It grants free transforms, memory, weight loading and
drain to this ordinary class. Different routing or nonlinear
decoding can invalidate the bound.

## How to fit the residual

One extra tick supplies 128 signed biases. Before this
uniform time shift, the 256-byte source starts tile i at
1024+8i. Each tick contains two 128-byte input sites.
The four center sites 5, 6, 9 and 10 occupy distinct
offsets 2 through 5. Copy one vector at each of these
offsets into a single-access buffer of 550 tile slots.
Read four vectors from 5422+8i at offsets 0 through 3.
These reads use phases 6, 7, 0 and 1 of the source period.
Four registers feed two successive half-vector uses each,
starting at 5425+8i. The prior 128-byte spatial drain now
feeds 64 signed sums per tick. Incorporate the fixed bias
and the shifted skip in 17 bits and round and clip over
two pipeline stages. Return 64 bytes per tick.

The checker replays the earlier four groups. Activation
and result panel schedules alternate modulo two groups,
each panel confined to a fill group and a read group.
Extending the same pattern changes only the number of
sweeps and the final drain. The skip schedule and output
ordering are checked explicitly over all 64 groups. All
signed 17-bit values are tested against independent rounding.
This is a symbolic service and operation audit. There is
no simulation of millions of matrix products.

| Quantity | Result |
|---|---:|
| Tiles | 16384 |
| Delivered 8-bit codes | 8388608 |
| Cold overhead in ticks | 5428 |
| Finish including the last code, exclusive | 136500 |
| Ordinary issue lower bound | 139264 |
| Minimum tick difference | 2764 |
| First strict bound in groups of 256 | 43 |
| Global bytes | 42205440 |
| Argument bytes including side storage | 1815552 |
| Result bytes | 2097152 |

There are 2200 live skip vectors at peak. The 549-slot
version overwrites live data at tick 5419. Waiting for
the spatial drain before reading collides at tick 5427.
The carried 8192 bytes from the generic predecessor are
removed using the trained row test. The allocation adds
281600 bytes of skip slots and a 2048-byte allowance for
staging, biases and registered arithmetic. Array links and
control logic remain separate from storage budgets.

## What would change the decision?

At most 2763 extra integer ticks preserve this strict
certificate. With an unchanged counted schedule the ratio
of paired to ordinary clock frequency must exceed
136500/139264 for a guaranteed elapsed-time advantage.
The result is conditional on simultaneous ports, separate
weight movement, vector throughput, the defined operand
interface and the final-code requirement. A shared source
and sink, altered surfaces, skipped ties, overlapping input
patches or more flexible ordinary routing require separate
analysis. An odd modulus or another early inverse using two
partial sums can tie the issue count. No measured chip,
whole-frame or energy advantage is asserted.

Run `python -B scripts/verify_residual_finish.py` from the
repository root with Python 3.12.16 and the standard library.
Compare residual-finish.json exactly. The [workflow](../../../.github/workflows/residual-finish.yml)
requires only the prior trace and both schedule scripts.
