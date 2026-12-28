# What does it cost to protect a successful fixed race?

[Exact factors with five or six workers](protected/README.md)

[Original comparison](README.md) · [Verifier](../../../../scripts/pbqp_protected.py) · [Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52247060182) · [Original matrices](../races/README.md)

## Two policies that fit on one line each

Run volume and fixed orders 0, 6, 14, 17, 20 continuously. Use a seventh
worker as follows. Keep every paused order's progress.

| Rule | First 36 rounds | Repeat thereafter | Comparison race | Sharp factor |
|---|---|---|---|---:|
| A | Alternate 3, 15 | 3, 15 | Six dedicated plus 3 and 15 | 2 |
| B | Repeat 3, 5, 15, 15 nine times | 3, 5, 3 | Six dedicated plus 3 and 5 | 19/5 |

Both schedules finish within twice the per-graph best of 32 orders for
all 4,224 photo graphs. They never finish later than the six dedicated
searches on **any** positive count vector. The last column also limits
delay relative to the indicated eight-way race for arbitrary counts.
It bounds expansions in parallel rounds under free switching. A and B
keep eight and nine states respectively, including volume. These are
different requirements from minimizing [peak state](../races/cutoffs/README.md).

## Why seven workers

A timetable that never loses to a given race has to run all its
orders continuously. Otherwise, make one missing expansion the first
proof on that order and all other proofs arbitrarily late. This
argument uses arbitrary counts, one expansion per order per round,
a common schedule and no feedback before the first proof.

The static five retained volume and 0, 14, 17, 20. They miss eight
photo deadlines. On a sixth worker the following three obligations
already conflict. Indices are zero-based TAEF1 output graphs.

| Graph | Deadline | All qualifying backup orders and their expansion counts |
|---:|---:|---|
| 808 | 2,932 | 3 (1,466) |
| 1,375 | 3,476 | 5 (2,318), 6 (3,430), 9 (1,738) |
| 1,646 | 2,586 | 6 (2,119), 7 (1,501), 8 (1,578), 10 (2,051), 11 (1,293) |

Distinct winners require at least 4,497 expansions by 3,476.
Sharing order 6 costs at least 4,896 including order 3. Either
exceeds one worker. A and B attain seven even while protecting
the static six. With six protected, the remaining misses are 105,
808 and 1,184. Order 15 needs 18 expansions by 36. Order 3 needs
1,466 by 2,932 and 1,474 by 2,948. Alternating suffices.

## Why an apparently harmless tie changes the fallback

Protect the six dedicated searches and meet all photo deadlines with
seven workers. Both eight-way references also meet all those deadlines.
For A the extra worker cannot run both missing orders in round one.
Giving the omitted order count one proves a factor of at least two.
Alternation attains it.

For B, a factor below 3.8 would require ten expansions each of 3
and 5 by round 37. Otherwise one of these two orders could be the
sole cheap proof at count ten. TAEF1 graph 105 needs 35 steps on
5, 18 on 15 or 31 on 22 by round 36. Even allowing credit for the
ten steps on 5, these options need at least 45, 38 or 51 total steps
respectively by round 37. All exceed 37.

Schedule B serves expansion k of 3 and 5 at rounds 4k−3 and 4k−2
through k = 9. Both meet the factor 19/5. The tenth units arrive at
37 and 38. Each subsequent unit needs at most three more rounds.
The generated count vectors in the lower bounds need not occur in a
decoder. No general wall-time or end-to-end speedup follows.

## Retrospective comparison

The reversal in the [transfer test](README.md) motivated this
construction. We used the original matrices for the proofs and replayed
the same generated calibration after the fact. These numbers are
descriptive. They are not another blind test.

| Workers and policy | Photo misses | Generated misses | Sum of generated rounds |
|---|---:|---:|---:|
| 6 dedicated | 3 | 7 | 13,253,592 |
| 7 with A | 0 | 6 | 13,251,134 |
| 7 with B | 0 | 6 | 13,248,075 |
| 8 dedicated with 3 and 15 | 0 | 6 | 13,181,012 |
| 8 dedicated with 3 and 5 | 0 | 6 | 13,180,980 |

A and B improve on the six-way finish time on just one and four
generated graphs respectively. Equal miss counts need not give
identical finish times. The worst ratio to the 32-order reference
on this capture is 5837/1565 for all five policies.

## Exact check beyond the three-graph proof

Fix a winning order j for each uncovered graph. Write w for required
work and D for the deadline, with w ≤ D. At time T each assigned
graph forces at least max(0, w − max(0, D − T)) steps of that order.
Take the maximum within each order and sum across orders. The least
extra worker count is the largest ceiling of that sum divided by T
over the distinct deadlines. With no uncovered graphs it is zero.

To see sufficiency, send each increase of an order's required prefix
to its eligible slots up to the corresponding deadline. Give a slot
unit capacity to its round and give the round worker capacity to the
sink. In a cut with T round nodes on the source side, taking any
increase with deadline D on the source side forces all its order's
slots through D onto that side. At least max(0, D − T) unit arcs
then cross the cut. For each order take the latest such deadline.
The source-side increases minus those crossings are bounded by the
order maximum above. All cuts cover total required flow. Between
deadlines the sum of the maxima is convex, so checking the endpoints
suffices. An integral flow assigns service. This specializes the
[network cut argument for preemptive scheduling](https://doi.org/10.1002/net.22202)
to shared search prefixes.

The verifier checks 10,648 three-order milestone sets against every
short table of service. Then it assigns the actual missed graph deadlines
to orders, pruning infeasible partial assignments. In the archived
[offline kit](../../../../docs/verification-archives.md) run
`python verify.py 9`. Alternatively, from this repository's root run
`python3 -B scripts/pbqp_protected.py reports/statistics/2026-12-28-pbqp-geometry/latent/latent.json`.
