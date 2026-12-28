# How much delay remains unavoidable with fewer than seven workers?

[Protected race](../protection.md) · [Winning orders and lower certificates](protection.json) · [Search](../../../../../scripts/pbqp_protection.py) · [Exact check](../../../../../scripts/pbqp_protection_check.py)

## Result

One worker runs volume continuously. The comparison race is volume plus
dedicated orders 0, 14, 17 and 20. Require a common timetable to meet
every twofold deadline on the 4,224 photo graphs. Also require completion
within a factor R of that five-way race on **every vector of positive
integer expansion counts**. Such a vector need not occur in a neural
network. There is no feedback before the first proof. Resume and migration
are free, with one expansion per order per round. State slots are unlimited.

| Total workers | Minimum R | Graphs excluding a smaller R | Tested cuts | Required protected work per order for a strict improvement |
|---:|---:|---:|---|---|
| 5 | 1159/642 | 13 | 3,476 and 9,064 | 1,926 and 5,021 |
| 6 | 983/873 | 5 | 2,948 | 2,619 |
| 7 | 1 | No loss possible on a unit proof | — | Full service |

The seven-worker solution has a two-step [periodic description](../protection.md).
For five and six workers the upper certificates are assignments of
the 165 graphs missed by volume to winning fixed orders. The verifier
constructs the actual timetable and replays all 195,680 rounds in
each case before switching to permanent service of the protected four.
The remaining claims are about proof rounds, not solve time.

## Proof of feasibility

For a fixed order, a milestone (w,d) requires w expansions by round d.
For each graph assigned to the order add its required work and deadline.
For a protected order add (k, floor(Rk)) for all positive integers k.
These latter commitments are necessary because that order might be
the only cheap winner at count k. They are sufficient by applying the
bound to the actual winning order of the static race. Volume is already
dedicated. Up to the last fitted deadline D, the reserve at time T
is ceil((T+1)/R) − 1. After D, four workers can give one unit per
protected order every round. A reserve for R ≥ 1 grows by at most one.

Each unit k has a tightened deadline equal to the earliest d − w + k
among milestones with w ≥ k. All these deadlines strictly increase
along an order. The number due by T is the maximum, across its
milestones, of max(0, w − max(0, d − T)). This counts a shared prefix
only once. Sum across orders and compare to (workers − 1) times T.

That inequality at every T is sufficient. In each round give one
unit to each of the earliest due distinct heads up to worker capacity b.
At the start of round t suppose at most b(T−t+1) units remain due by
every T ≥ t, and all earlier deadlines are met. If at least b orders
have work due by T, the step removes b such units. Otherwise it serves
every such order. Within each order the deadlines strictly increase,
so each can then have at most T−t remaining units due by T.
This proves the invariant for all T at once, starting at t = 1.
The check uses order ID to break ties. An earlier attempt to operate
backwards by remaining queue length failed on this input
([diagnostic run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52251596224)).

## Proof of necessity

For any strictly smaller ratio, by time T every protected order
must have received at least floor((T+1)/R) units. Otherwise the
next unit k has kR ≤ T+1 and would be required strictly before T+1.
At the listed cuts, combine these strict floors with each chosen
winner's mandatory service by taking maxima within each order.
The verifier tries every eligible assignment on the small subsets,
pruning when a single cut exceeds capacity. It rejects every branch
after 1,868 distinct assignment states with five workers and 73 with
six. The choice of winner must agree across both cuts. The upper and
lower checks use only integers and rational arithmetic. Neither relies
on a solver status, an assumed grid of possible ratios or a runtime limit.

## What happens to ordinary workloads?

| Workers | Source | Misses | Earlier than static | Later than static | Total rounds | Worst ratio to static |
|---:|---|---:|---:|---:|---:|---:|
| 5 | Original | 0 | 11 | 1,140 | 38,910,746 | 1781/989 |
| 6 | Original | 0 | 14 | 774 | 36,418,900 | 735/653 |
| 5 | Generated | 18 | 1 | 515 | 14,304,013 | 3603/2000 |
| 6 | Generated | 10 | 3 | 338 | 13,474,101 | 422/375 |

This is retrospective replay. The static race missed eight original
and nine generated deadlines. The protection guarantee bounds relative
delay, not the number of transfers that meet a twofold deadline.
Use the static control if only average rounds on these inputs matter.
The gains attributed to the residual bound in full decoder export are
from a separate experiment that schedules independent graphs.

## Reproduce

Run `python3 -B -S scripts/pbqp_protection_check.py reports/statistics/2026-12-28-pbqp-geometry/latent/protected/protection.json`
from the repository root or check 10 of the [offline archive](../../../../../docs/verification-archives.md).
The [search run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52251280255)
uses a scaled objective to propose candidates. Other winning assignments
may yield different average performance. The [verification run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52251832709)
rebuilds the certified schedules without external packages.
[Search environment](environment.txt) · [Search workflow](../../../../../.github/workflows/pbqp-protection.yml)
