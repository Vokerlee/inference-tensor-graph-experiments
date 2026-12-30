# A cold schedule for a 26-issue integer convolution

[Fixed test](../../../data/staged-service-20261230/README.md) ·
[Line arithmetic](../../../scripts/staged_lines.py) ·
[Address replay](../../../scripts/staged_banks.py) ·
[Service audit](../../../scripts/verify_staged_service.py) ·
[Record](staged-service.json) ·
[Hosted CPU](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52692196349)

**Decision.** The previous 64-byte final sink precludes an interval below
32 ticks per 4 × 4 block. Reducing the matrix work alone cannot remove
this limit. A different implementation sustains 26 in the resource model
below. Its cold finish is 330006 ticks against at least 331776 ordinary
issues under a staged line contract. The gap is only 1770 ticks.
The comparison with unrestricted fusion is unresolved.

## What changes

Reuse the [trained integer ranges](../2026-12-27-dense-operands/README.md)
and [designed residual](../2026-12-27-residual-finish/README.md).
The [four-output service model](../2026-12-27-paired-spatial/README.md)
is the port reference. A block now covers 16 adjacent output positions
with 128 inputs and 128 outputs per site. Supply 96 groups of 128
independent 6 × 6 patches including duplicated halos. Pretransformed
weights and coded inputs are in on-die memory at entry. Neither the
graph nor independent delivery is an observed decoder workload.

The vertical transform P uses four forms of absolute coefficient sum
two and three of sum four. Apply P again to the first four, and two
adjacent short transforms S to each of the other three. This gives
4 × 7 + 3 × 8 = 52 channel dots. Issue two at once. The operand bounds
are 8D for activation peak D and 9G for weight peak G = 7. The published
SDXL peaks 13, 15, 16, 16, 14 admit three layers. The SD 1.5 peaks
11, 15, 14, 15, 14 admit all five. At peak 16 the checker constructs
a forbidden magnitude 128. No change of precision or retuning.

Return two 16-bit residues modulo 65535 per column. Denominators
are powers of two, so inverse division is a rotation. Decode each
signed spatial sum in [−32767,32767] before skip addition, rounding
and clipping. This range follows from the archived peak selection.
The checker compares all 324 single-channel input/tap basis products
with direct filtering, both signs of a 128-channel stress case reaching
138240 before folding, and all 131072 signed 17-bit rounding inputs.
The basis verifies a bilinear identity modulo 65535. It does not
replace the direct signed-range condition. The traffic replay uses
record identities, without executing each of the scheduled dots.

## Critical resources

One tick is a modeled issue interval. Each front lane handles one
128-element add or subtract per tick. Each back lane handles one
128-element modular add or subtract with fixed rotations. A line
executes sequentially on a lane, with double-buffered registers between
stages. Tick counts assume single-tick dependent operations, sufficient
register access, fixed routing and separate matrix weight wires.

| Work in one 26-tick interval | Assignment | Busy ticks per lane |
|---|---|---|
| Vertical input for one block, horizontal input for its predecessor | Three lanes each run two P then one S. Two run two P each. | 26, 26, 26, 18, 18 |
| Horizontal inverse for one block, vertical inverse for its predecessor | Two lanes each run two P, one runs three S, two run two P each. | 22, 22, 24, 22, 22 |
| Fold and align partial sums | One residue per half and column after 256 array ticks | One additional pipeline stage |
| Final bias, skip and signed rounding | 128 scalar results per active tick | 16 active ticks, two stages |

The literal circuits require 114 front and 112 back vector operations.
Four shared lanes offer only 104 slots per side. Five suffice for each
side in this assignment. This is a circuit-specific count. The check
does not exclude a different factorization or fewer operations.

## Panel order and allocation

Use 26 weight panels of 32768 bytes. A group lasts 3328 ticks.
Alternate two contexts. Row and column skew apply equally to issue
and reload. One 256-byte local weight read per tick fills the other
context in 128 ticks. The closest replacement follows last use by one
tick. The argument and result stores each have two single-access banks.
A full pair of result buffers would take 3407872 bytes, above 2 MiB.

For tile t, panel j and group g, use bank (t XOR j XOR g) modulo two.
The tile stream enumerates panel within tile. At group offset i the
matrix stream takes panel floor(i/128) and swaps the local tile i mod 128
with its neighbor if the panel and floor(i/26) have different parity.
Both streams now have the same bank color within a group. Consecutive
groups therefore read and write opposite banks on every tick.
Disabling the swap gives 1664 collisions per overlapping period.
Results reverse the direction of the permutation.

Each two-tick pair reads one old record in each bank and writes
the spare slot of each bank. The released addresses become the next
two spares. Two independent 16-bit address tables alternate between
read and write groups. The replay checks every read identity, bank
and overwrite on all 319488 records in each store. Tags in the
checker represent payload identity. The allocation includes address
tables, stage registers, temporaries, control allowance, two contexts,
a full 512 × 256-byte ring reserve, bias and skip registers.
Array registers, interconnect and skew lines are separate assumed
hardware. The gather can feed registers directly from the source.

| Allocated storage | Bytes | Limit in bytes |
|---|---:|---:|
| Arguments | 1966080 | 2097152 |
| Results | 1798400 | 2097152 |
| On die outside those stores | 57475328 | 67108864 |

## Cold and steady timing

After one bias tick, 3328 ticks of weight loading and 128 reserved
startup ticks, block i starts at T = 3457 + 26i. Its 36 input sites
use 18 successive 256-byte reads, with the 16 center sites last.
The remaining eight source slots retrieve the center of an older
block from the same memory. These reads use all remaining steady
source bandwidth. The final vectors use a separate 128-byte sink
and overwrite only the original border portion after consumption.

| Event | Tick |
|---|---:|
| First argument panel write | 3535 |
| First matrix issue | 6863 |
| First result panel write | 7120 |
| First result collection | 10448 |
| Eight center reads for block i begin | T + 7064 |
| First skip use for block i | T + 7069 |
| First final output for block i | T + 7071 |
| Final exclusive tick | 330006 |

The cold overhead is 10518 ticks. The old sink alone requires
393216 ticks for the same number of output bytes. This is a traffic
lower bound on that sink, not the time of a tested implementation.

## What the comparison can exclude

The ordinary staged competitor forms exact real or complex horizontal
lines in each fixed vertical mode, with one spatial direction per
ordinary issue serving one mode. It can mix all independent blocks
horizontally. For a mode of real dimension q and B blocks, the six
input sites give 6qB independent coefficients per channel. Remove
3qB directions independent on the first three of four horizontal
outputs. A lost line is then determined by those first three positions
of the first tap response, since the next tap shifts by one site.
At least 3qB dimensions per channel survive. Two features per channel
per remaining issue require at least 4.5qB issues including the removed
ones. The vertical input map must retain six dimensions in total,
giving 27B. This bound uses an exact linear factorization. For trained
specialization one full-rank input channel, common directions and
two features per channel allow the corresponding right-inverse test.
Demanding only final codes does not force the intermediate contract.

The cold schedule beats 27B starting with 83 whole groups. For 96
groups and unequal clock rates the frequency ratio must exceed
330006/331776 for a certified wall-time lead. For arbitrary fusion
the available 22.5B bound is only 276480 ticks. Do not extrapolate
to continuous shared strips, programs that bypass the line results,
physical clock parity or end-to-end inference. Reopen if the actual
producer, sink or competitor changes these conditions.

## Reproduce

From the checkout containing this record, use Python 3.12.16 with
assertions enabled and no third-party packages.

```sh
python -B scripts/verify_staged_service.py
cmp staged-service.json reports/statistics/2026-12-30-staged-service/staged-service.json
```
