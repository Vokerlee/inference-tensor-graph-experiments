# Optimal worst completion at fixed worker counts

[Earlier deadline formulation](README.md) · [Count matrices](../README.md) · [Schedules](minimax.json) · [Static controls](ratios.json) · [Second objective](preserve.json)

We give the scheduler the worker count and minimize the worst completion
ratio over the same 4,224 inputs. This removes the choice of a factor
of two. For each graph the denominator is the least expansion count
among the 32 fixed orders. One worker follows volume continuously.
The other workers start from the same empty state on every input and
have no information about that input until the first proof. Each worker
and order can take at most one expansion per round. Pauses and migration
are free, with no bound on retained states. Static workers keep one order each.

| Workers including volume | Best static ratio | Best pausable ratio | Static backup IDs | Lower witness size | Rounds tested in lower witness |
|---:|---:|---:|---|---:|---|
| 4 | 53/18 | 3780/1681 | 0, 17, 20 | 20 | 3,731 and 9,997 |
| 5 | 3645/1466 | 4607/2333 | 0, 16, 17, 20 | 17 | 7,266 |
| 6 | 3121/1293 | 9927/5354 | 3, 5, 17, 20, 26 | 18 | 6,624 |

Both columns optimize a maximum on this collection. The theoretical
rounds exclude setup, switching and cancellation. The comparisons
allow the pausable strategy to retain more states. No runtime or
out-of-sample guarantee follows.

## Verification without the optimizer

For a claimed optimum r and denominator m, test the deadline floor(rm)
and then ceil(rm) minus one. The second test rejects all strictly smaller
ratios simultaneously. For static workers, cover the eligible-order sets
of graphs missed by volume. Branch on every member of an uncovered set,
discarding the sets it covers, until no worker remains or all are covered.

For a pausable order with work w and deadline d, service required by t
is at least max(0, w − max(0, d − t)). For each assignment of graphs to
winners, each order must receive the largest such demand among its assigned
graphs. At each listed round reject a partial assignment as soon as the sum
exceeds available backup slots. Every assignment on the lower witness fails.
The upper check emits a schedule from milestone deadlines, enforces one
slot per order and worker per round, and replays all 4,224 graphs.

The lower check at five workers visits 13,211 memoized states. It needs the
original counts on only 17 graphs. The stored worker assignments are
certificates of coverage for the full input set. They do not select a
different timetable at runtime.

## Preserving individual completion times

At five workers the first minimizing schedule beat the listed static
control on 30 inputs, lost on 913 and tied on 3,281. Minimize the number
of losses among all schedules with the same optimal ratio. Use the same
static IDs throughout. They differ from those selected to minimize the
number of misses at twice the reference.

Of 4,224 inputs, 172 have a hard deadline missed by volume and 1,020
have a strictly earlier static finish than both volume and the hard
deadline. These sets can overlap. Require every hard deadline and as
many of the earlier static deadlines as possible. An earlier proof
on a given graph satisfies its hard deadline as well.

The second schedule beats the control on **39**, loses on **578** and
ties on **3,607**. It uses nine backup orders. At 18 selected rounds
the capacity constraints already force at least 578 losses. The lower
test allows different allocations at different rounds without enforcing
consistency between rounds. This relaxation favors the scheduler. Even
there, a second CP-SAT formulation returns the same integer lower bound.
It permits multiple winners instead of selecting exactly one. Both
formulations use OR-Tools 9.14.6206. The independent lower check below uses the service
limits of real schedules, including the unit rate of each order.

This limit is relative to the specified static orders. It does not imply
that every choice tied on the first objective has identical behavior.
Optimizing worst completion can delay many individual proofs.

## Individual and joint losses

Among the 1,020 targets, **526 cannot be attained individually** at
the five-worker minimax ratio. The remaining 494 can each be attained.
At most 442 of them can be attained together. Thus at least 52 losses
result from competition between individually attainable deadlines.
Each test uses a common timetable for all 4,224 inputs. Timetables may
differ between tests. Selecting a schedule using the identity of the
current graph is outside this model.

1. Enumerate the service that the 172 hard deadlines force at round
   7,266. The 17 graphs in the ratio witness determine the initial
   branching order. Use the non-strict deadlines for every graph.
   If a graph is already covered at the cut, no increase is necessary.
   Otherwise branch on each potential winner and raise its service to
   the required minimum. Reject total service above 29,064. Every valid
   timetable dominates at least one of the resulting 43 vectors.
2. At all 18 cuts bound each order by the remaining capacity after
   serving the other orders at their lower bounds. Service never
   decreases and grows by at most one per round. Remove winners that
   cannot meet their demands at every cut. A sole remaining winner
   for a hard deadline forces its complete demand vector. Repeat until
   stable. Eight cases survive. Their union excludes 522 targets.
   Testing each remaining candidate with a forced winner excludes one more.
3. To exclude a solution retaining 443 targets, let S be the number
   still possible minus 443. Reject negative S. For each order take
   the optional targets that only it can meet. Their (S+1)st largest
   demand at each cut is compulsory when the set has at least S+1
   elements. Propagate again. For an undecided target try omission and
   each possible winner. Required targets have no omission branch.
   All branches fail. The stored 442 guide search order only.
4. Force each of the three outstanding deadlines in turn using
   [50 cuts](individual.json) and enumerate unpaid hard deadlines.
   All assignments fail. [Five additional schedules](individual.json)
   meet disjoint lists of 36, 8, 4, 2 and 2 requested targets while
   meeting every hard deadline. These counts refer to the lists assigned
   for verification. A schedule can meet other targets incidentally.
   No minimum number of schedules is asserted.

[Lower test](../../../../../scripts/pbqp_loss_bound.py) · [Construction](../../../../../scripts/pbqp_individual.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52277763183) · [Environment](individual-environment.txt) · [Independent test](../../../../../scripts/pbqp_individual_check.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52278045705)

## Reproduction

Run at repository root with Python 3.12. The first three commands use
only the standard library. The last additionally requires OR-Tools.

```sh
d=reports/statistics/2026-12-28-pbqp-geometry/races/schedules
python3 -B scripts/pbqp_minimax_check.py "$d/minimax.json" "$d/ratios.json"
python3 -B scripts/pbqp_preserve_check.py "$d/preserve.json"
python3 -B scripts/pbqp_individual_check.py "$d/individual.json"
python3 -B scripts/pbqp_preserve_check.py "$d/preserve.json" --exclude
```

[Ratio search](../../../../../scripts/pbqp_minimax.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52263297299) · [Environment](minimax-environment.txt) · [Independent replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52264137402)

[Second optimization](../../../../../scripts/pbqp_preserve.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52264549284) · [Second formulation and replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52265917546)

Earlier feasibility and maximization runs with coupled service variables
hit their solver limits. Neither run established a lower bound of 578.
The successful check drops that coupling and minimizes missed deadlines.
