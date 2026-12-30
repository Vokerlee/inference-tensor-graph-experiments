# Trading register state for reads at a normalized binary projection

**Decision.** With 5,120 bits per lane and scratch limited to the
size of the input, use pooled pages among the tested exact plans.
A separate first page per band meets the time target but fails the
capacity comparison. The pooled plan needs 8 MiB over 128 independent
lanes, below the 12 MiB packed input. This is a deterministic stream
model. The test does not time an accelerator or run a trained network.

## Output and controls

For each lane take 65,536 unsigned 12-bit codes, a fixed balanced
sign row, its dot product P and the sum D of absolute deviations
from the actual mean. Return one bit for 2P > D + 1. The oracle uses
twice the sum of positive centred residuals. The handlers use absolute
values. Both multiply the comparison by the length for integer arithmetic.

One code arrives per tick and each lane has a private 16-bit read or
write port. A data-dependent register update, packing and the optional
store must fit in the arrival tick. Playback can decode three codes
per tick. Setup and two 64-entry sweeps have a combined allowance of
384 ticks. No overlap between acquisition and playback is credited.

| Method | Local bits per lane | Reserved MiB for 128 lanes | Acquisition plus completion, model ticks |
|---|---:|---:|---:|
| Direct 12-bit log with full scan | counters and fragment | 12 | 114,688 before control |
| First page per band | 4,979 | 38 | at most 78,208 |
| Pooled pages with byte links | 5,112 | 8 | at most 78,256 |

A raw 4,096-bin table of 17-bit counts alone costs 69,632 bits.
The script also evaluates a distinguishable-history count giving
a 5,600-bit lower bound when no external state is retained.

## Why these cases

Split at the high six bits. Store the low six bits for at most half
a lane per band, then use an exact 64-counter histogram for any excess.
Only one band can overflow. The global sum determines the mean.
Counts and sums settle every band on one side of it. For the remaining
band the absolute value of the sum bounds the deviation from below,
and the line joining the endpoint deviations bounds it from above.
Replay only if the answer is undecided. The alternative with this
screen disabled is checked on every stream.

All 14 initial streams and all 22 pooled streams agreed with the
oracle in both modes. The two near-threshold inputs share sums,
extrema and signed projection. Moving two equal values of the
same sign by opposite units changes D from 14 to 16 with P = 8.
They require the full 12,336 reads in the pooled handler. A coherent
input with the same playback length needs none after screening.
The allocation stress case uses all 256 pages. The 341-record band
decodes from 128 words and a register fragment containing a link.
A page holds 340 codes plus an eight-bit link in 128 words.

For an alternative directory with an ordinary count and offset
sum per fixed range, all widths at most 16 require at least 9,472
bits. A wider range needs at least five bits per packed record.
On the positive example above translated into that range, more
than six unobserved words leave two ordinary same-sign values
whose low two bits can change undetected. This gives at least
86,010 ticks even for adaptive reads from such direct logs.
It assumes unchanged order, full-width fields, no cap and no
other value-dependent messages or stored copies. This comparison
does not exclude compressed statistics or a different organization.

## Limits and reproduction

Port sharing, slower address arithmetic, the cost of the register
arrays or a different output can reverse the decision. No incidence
rate is estimated from these deliberately chosen cases. The
[predictions](../../../data/range-replay-20261230/README.md)
precede the respective checks.

At [9b902291b0c7](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/9b902291b0c742ff0be5807a896b8fbe96cb320e)
run `python3 -B scripts/range_replay.py` and
`python3 -B scripts/linked_replay.py` with CPython 3.12.16 and
assertions enabled. The [pooled job](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52810058886)
reproduced the [first output](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52809104110)
byte for byte. SHA-256 values follow.

- [range-replay.json](range-replay.json) `abc8a13d80c81e692596284d75d16dfd8b7d140e598cb4139bbce5ac0b49d749`
- [linked-replay.json](linked-replay.json) `9753c778a3ad648dc16376bd509db9f3fc178a8401947fd6ed264ff1df3b1989`
