# Can a sequence of small changes improve a pairwise local minimum?

[Endpoint distances](../2026-12-27-pbqp-distance/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Two-position steps strictly reduced the smallest possible peak cost on
**all nine** missed minima, including four where we only bounded the
one-position peak. This describes the difficulty of taking an uphill
step. It does not show that either neighborhood finds a cheap path quickly.

For the 226 distinct integer objectives in the [census](../2026-12-27-pbqp-census/README.md),
start from the best of nine pair-descent runs. Each refinement separately
keeps the better of its result and that initial solution.

| Refinement | Rows reaching a global minimum |
|---|---:|
| None | 217 |
| Pin each alternative in turn, descend, release and descend | 219 |
| Restart descent at 72 random assignments | 218 |
| Explore up to 64 cheapest frontier states with one-site moves | 217 |

Nine positions and eight alternative labels per position give 72 forced
starts. Random starts use seed 59123. Work per start varies. These counts
measure solution quality only. All counts concern the sampled distinct
objectives, not the distribution of rows in a complete decoder.

## Minimum peak above the starting cost

Let x be the incumbent and E the integer objective. Consider all paths
from x to any strictly cheaper assignment with at most r changed labels
per step. B(r) is the minimum over those paths of the maximum excess
E(y) − E(x) over visited assignments y. Intermediate costs may rise.
The column h counts positions in a nearest cheaper endpoint. Compare
peak values only within a row because the integer scales can differ.

| Digest prefix | h | B(1), exact or interval | B(2), exact |
|---|---:|---:|---:|
| cb880b0e | 6 | [104543988, 529479286] | 60681934 |
| 63d77d54 | 5 | [116313002, 270671251] | 56331065 |
| 47b8a624 | 3 | 366294354 | 18665553 |
| 59f539f9 | 5 | [213116593, 488065955] | 61111908 |
| c7b006b5 | 7 | 599611918 | 282042475 |
| 75d07da0 | 4 | 125869916 | 27018451 |
| 81ac1b2f | 7 | 12829101 | 7506620 |
| 52b74272 | 7 | [273914086, 1948600924] | 65533933 |
| 2dd71081 | 8 | 9714019 | 6545998 |

## Verification

First obtain an upper bound by changing subsets of the h differing
positions to their target labels. Dynamic programming over subsets finds
the best order within this restriction. For the unrestricted search,
grow a connected set from x by visiting a cheapest adjacent assignment.
Any path to an improvement outside that set must cross its frontier.
The largest minimum frontier cost seen before reaching an improvement
is therefore a lower bound. Parent links give a path attaining that
bound when a cheaper assignment is reached. States at or above the known
upper bound cannot improve it. Exhausting the remaining frontier closes
the bound as well. If a resource limit intervenes, retain both bounds.
The run allowed 500,000 expansions and a frontier of 4,000,000 states.

[Refinements](escape.json) · [Bounds, paths and signed costs](barriers.json) ·
[Heuristics](../../../scripts/pbqp_escape.py) ·
[Verifier](../../../scripts/pbqp_barrier.py) ·
[Search](../../../scripts/pbqp_barrier.cpp) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/135a68c86ab941130eb77d636ba5a138d407c15a/.github/workflows/pavt-escape.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52170193962).
