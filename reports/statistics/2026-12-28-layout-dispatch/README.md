# When must the dispatcher wait?

[Profiles and replay](../2026-12-28-layout-lookahead/README.md) ·
[Cut witnesses](cuts.json) · [Delay counts](earliest.json) ·
[Native timings](native) · [Tables](native/tables.json)

## Finding

For binary layouts a correct dispatcher can commit as soon as one
transition minimizes cost for every continuation of the observed masks.
The requirement is exact minimum total profiled time for every word,
including words outside any calibration policy. Each block must at least
receive its own mask. Previously read masks remain available.

At a cut, each completion admits one or both layouts on shortest paths.
Two completions forcing opposite layouts prevent any earlier decision.
Conversely the current chosen prefix is shortest for its endpoint and
extends to an optimum for every remaining completion. Consider the set
of next layouts it can reach by a shortest prefix. This set intersects
each completion's optimal layout set. If all those sets intersect each
other, these nonempty subsets of a **two-element** set have a common
layout, reachable from the chosen prefix. Commit to it and repeat.
Ties cannot force more observations at later cuts. With three layouts
the sets {0,1}, {1,2}, {0,2} break the intersection argument.

The [adaptive census](../../../scripts/layout_earliest.py) evaluates both
endpoints of the attainable continuation cost difference. If the decision
is ambiguous it branches on the next mask. Equal incoming layout, unread
portion of the observed word and peak delay merge at a given block.
Counts represent distinct prefixes. At a cut multiply by the number of
still unseen tails to count complete words. This procedure can be
exponential in a long ambiguous window.

## Scope of the delay

For ResMLP-12 with two threads only 201,326,592 and 134,217,728 of
68,719,476,736 words force a peak of three future masks in the two
captures respectively. These are counts, not a workload distribution.
In the first capture the two words in [the certificate](cuts.json)
agree for nine blocks yet require opposite layouts at block seven.
MobileNetV2 never needs an extra mask under any captured table.

The [independent conflict check](../../../scripts/layout_cuts.py)
also agrees with direct finite games on 320 small examples.
An independent all-prefix intersection check on 384 additional chains
covers 16,128 words, missing transitions and ties. It checks every
decision time and final cost for both tie orders.

## Native dispatch

The [compiler](../../../scripts/layout_compile.py) collapses equal
leaves and shares identical subtrees of the fixed-window policy. It
compares every defined entry with the uncompressed table. The packed
format uses two-byte codes, including roots. The dense table uses one
byte per slot. The two depth-three tables shrink from 74,896 bytes
to 544 and 496 bytes. At depth zero the dense encoding is smaller.

The [C++ comparison](../../../scripts/layout_native.cpp) checks the
cost of all three methods on 4,096 seeded words per profile. It times
31 shuffled rounds after five warm-ups. Methods 0, 1 and 2 are backward
dynamic programming with reconstruction, dense, and packed dispatch.
The timing includes writing one kernel per block. It excludes compilation,
input generation, verification and execution of the selected kernels.
Counts of reads in the compressed implementation are separate from the
earliest possible commitment times. The profiler's thread count labels
the input cost table. All dispatch timings use one thread.

## Price of limiting lookahead

For a fixed delay h, [the minimax program](../../../scripts/layout_regret.py)
minimizes the largest additive excess over any allowed request word.
The state contains the current layout, the revealed masks still needed
and the two offline prefix costs normalized by subtracting their minimum.
The adversary extends the visible buffer. The dispatcher takes a cheapest
action including the worst value of its successor. At each step subtract
the change in the offline minimum. At the end subtract the normalized
offline terminal cost. The subtractions telescope to the complete optimum.

| ResMLP profile | Greedy | h=0 | h=1 | h=2 | h=3 |
|---|---:|---:|---:|---:|---:|
| One thread A | 0 | 0 | 0 | 0 | 0 |
| One thread B | 3,689 | 3,689 | 0 | 0 | 0 |
| Two threads A | 217,016 | 183,677 | 34,032 | 16,857 | 0 |
| Two threads B | 188,798 | 170,780 | 12,540 | 5,048 | 0 |

All entries are worst excess costs in the measured **tables**, in ns.
All four MobileNetV2 profiles give zero. After reaching zero, any larger
delay can use the same policy. At depth two the two conflicting pairs
already attain the minimax lower bound. At depth zero the largest
single-cut margins of 37,335 and 36,770 ns understate the actual
worst losses because decisions at several blocks can accumulate costs.
One cannot infer the minimax price directly from a single pair.

The [raw results](regret/regret.json) include one adversarial word and
both routes at each tested horizon. An exhaustive game tree independently
checks all 700 horizon choices on 200 short chains.
[Run and software](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52202433310).

## Reproduction

From the repository root run `python3 -B scripts/layout_summary.py reports/statistics/2026-12-28-layout-dispatch`.
The original runs contain the commands in their workflows.

- [Cut checker](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199155526)
- [Prefix census](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52200508359)
- [Native dispatch](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199899262)

## Can two measurements use the same decisions?

Fix the request sequence and compare the two captures on one host at
one thread count. For a common route, the sum of its two excesses over
the two separate offline optima is nonnegative. Its minimum is the
shortest path under the sum of prices minus the two separate shortest
path costs. This gap is zero exactly when a common optimum exists,
including ties. A positive gap rules out a common optimum even with
unlimited preview. At least one profile must then pay at least half the
gap. The test treats both measured tables as given, not as ground truth
about future runtimes.

We tested two interfaces. A shared layout path allows the runtime to
pick a different kernel per capture on each edge. Add the two prices
after minimizing over kernels within that edge. For fully shared kernel
choices add the raw prices first. Discarding nonwinning kernels before
this addition could remove the best compromise. If every word has a
common optimum, an optimum for the summed table is automatically
optimal in both captures. Apply the original preview test to that table.

For each of the three plans we subtract the lowest reachable price from
its two prefix prices. The triple of resulting vectors determines the
next transition. A shift in the summed planner minus the other two
shifts contributes to the final gap. Keep both extremes of cumulative
gap per state, the multiplicity of the minimum and one maximizing word.
At the exit, only a minimum of zero counts as compatible. At most 15
triples were live at a cut in these runs. This is data dependent.

| Paired captures | Words | Shared layout impossible | Max gap, ns | Shared kernels impossible | Max gap, ns |
|---|---:|---:|---:|---:|---:|
| MobileNetV2, 1 thread | 4,294,967,296 | 0 | 0 | 4,227,858,432 | 6,326 |
| MobileNetV2, 2 threads | 4,294,967,296 | 0 | 0 | 4,160,749,568 | 5,995 |
| ResMLP, 1 thread | 68,719,476,736 | 12,348,030,976 | 212,487 | 47,580,184,576 | 596,934 |
| ResMLP, 2 threads | 68,719,476,736 | 13,263,156,330 | 95,117 | 40,488,907,476 | 349,894 |

These are combinatorial counts. They give no frequency estimate for a
specific workload. A common layout exists on MobileNetV2 even though
most words lack an identical optimal kernel sequence. Its largest summed
penalty stays below 6.4 microseconds. The four recorded requests also
include a real conflict on ResMLP. For budget label 0, sharing layouts
costs a combined 162,333 or 21,560 ns on one or two threads respectively.
For the other three labels the layout gap is zero.

[Exact counts and witnesses](compatibility/compatibility.json) ·
[Environment](compatibility/environment.txt) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52205754576) ·
[Source](https://github.com/Vokerlee/tensor-inference-experiments/blob/571848bb1987f2a83548b2129b747c2b3261a9a9/scripts/layout_compatibility.py)

Run `python3 -B scripts/layout_compatibility.py reports/statistics/2026-12-28-layout-lookahead/replay`
from the experiment repository root. The program checks 250 small pairs
by direct path and request enumeration, then analyzes the archived tables.
