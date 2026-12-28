# How many search orders, live states and workers are necessary?

[Original counts](../README.md) · [Disjoint sets](../coverage/README.md) · [Capacity proof](../schedules/README.md) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52232982329)

Without restarts, one common timetable meets every twofold deadline on 4,224 image decoder
graphs. It attains all three minima together. The reference is the best of
the **same 32 fixed orders on each graph**. One worker follows volume
throughout, counted as one rule and one state. Its permutation depends on
the graph. The other workers follow the same timetable on every graph and
stop on the first proof. Each order has a single serial state and may
perform at most one expansion per round. Restarts and information
exchange between searches are excluded.

| Resource including volume | Minimum | Why one fewer cannot work |
|---|---:|---|
| Search rules used over the whole timetable | 8 | Seven missed graphs need mutually disjoint sets of fixed backups. |
| Peak live search states | 7 | Five uninterrupted backup slots fail even on eleven graphs. |
| Workers | 5 | The service required by round 7,306 exceeds 29,224 expansions. |

The [joint schedule](resident.json) gives order 15 the first 18 rounds
on one backup worker. Three others may work at the same time. It then
retires order 15 and permits only orders 0, 3, 6, 14, 17 and 20.
Intervals are half open, recorded as [start, end, order ID].
We check all first proofs, including those from volume, and enforce
state exclusivity across workers. The state bounds count simultaneous
instances. They do not predict bytes, migration overhead or elapsed time.

## Why an uninterrupted schedule bounds peak storage

The live interval runs from a search's first expansion to its last,
including pauses. Move all expansions of an order to the front of its
own interval. Prefix service never falls. Every deadline still holds.
If at most q backup states were live, these shortened intervals can
run on q workers without pauses. Assign them in start order to an
idle worker. At most q − 1 other intervals overlap each new start.
Conversely q uninterrupted workers need only q backup states.
This proves an equality when the number of workers is unrestricted.
The recorded schedule also attains the storage minimum using the
minimum number of workers. This last fact is specific to the data.

For each graph missed by volume, choose a winning backup. On any
uninterrupted order its length must reach the largest assigned work W,
and its latest start is the minimum over assigned graphs of deadline
minus work. For a fixed assignment this is a job of length W with
completion deadline latest start + W. Each worker may sort its jobs by
deadline. Swapping an adjacent inversion preserves feasibility.

[The verifier](../../../../../scripts/pbqp_cutoff_check.py) branches on
the eligible orders for each graph of a small obstruction. It tries
all worker allocations in deadline order, identifying equal loads.
When a partial assignment cannot fit, no extension can fit because
lengths only grow and latest starts only decrease.
[Eleven graphs](cutoffs.json) exclude five uninterrupted backups in
191 assignment states. The full replay needs no optimizer.

## Can recomputation save storage?

[Restart schedule and lower witness](restarts.json) · [Construction](../../../../../scripts/pbqp_restarts.py) · [Independent replay](../../../../../scripts/pbqp_joint_check.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52243461549)

Count every attempt from its root. A search may discard its state
and later repeat the work. The dedicated volume worker stays active
in every case. The reference and all 4,224 deadlines are unchanged.

| Allowed behavior | Minimum total live states with enough workers | One schedule attaining this peak |
|---|---:|---|
| Pause, keep progress, no repeated runs | 7 | 5 workers with migration |
| Discard and start again | **6** | 5 workers with pauses or 6 without pauses |

The interval argument applies separately to each attempt. A restarted
attempt can win only on its own work. If two copies of one order overlap,
their union starting at the earlier time provides every required prefix
at least as soon. Thus overlapping copies cannot reduce the number of
slots required.

The earlier eleven-graph obstruction becomes feasible on five backup
lanes. For a lower bound, use the fourteen inputs in the `5.core`
record. For each input choose an eligible order and either assign the
proof to one of its existing attempts or create a fresh one. An unused
attempt serves no purpose. The finite enumeration therefore covers
arbitrarily many allowed restarts. Apply the same deadline packing
test to each partial assignment. All branches fail on four backup
lanes after 11,874 distinct assignment states. This proof uses only
integer arithmetic. It does not rely on an optimizer status.

For the matching upper bound, `6.jobs` lists twelve uninterrupted
attempts as [start, order, length]. Order 14 receives 267 steps at
time zero. At time 2,187 it starts over and receives 97,840 more.
The second attempt can finish a graph requiring 97,840 steps but
cannot use the discarded 267 to finish one requiring 97,841.
The checker reconstructs each finish time from a single attempt,
checks the peak at every start and verifies every deadline.

Those two constructions use different worker counts.
[An additional search](../../../../../scripts/pbqp_recompute.py)
tested [twelve restricted patterns](recompute.json) for combining
five workers with six states. Each specifies a succession of live
orders with variable handoff times up to round 8,500. Inside a phase,
divide at deadlines and assign each live attempt at most the interval
length, with at most four times that length in total. Progress resets
after discard. Previously completed proofs stay valid. All twelve
patterns were infeasible. [The check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52244626382)
replayed the two feasible endpoints. The next construction allows a different succession.

### Meeting all three minima with restarts

[Five-worker timetable](eviction.json) · [Independent replay](../../../../../scripts/pbqp_eviction_check.py) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52254352345)

The following construction closes the gap left by those twelve patterns.
The common timetable has four backup workers, free migration and at most
five simultaneously live backup states. As before volume occupies one
extra worker and state throughout. Thus **eight rules, six live states and
five workers** suffice simultaneously with restarts. The lower bounds apply to every schedule with the specified library and
dedicated volume worker.
The earlier proofs of the rule and worker bounds survive restarts.
Combining every repeated prefix of an order into uninterrupted progress
only improves its cumulative service on the worker relaxation.

A segment [start, end, order, attempt] gives that attempt one expansion
per round after start through end. All segments of the same attempt share
a state across worker changes and pauses. A new attempt starts at zero.

| Fixed backup | First live interval | Steps | Second live interval | Steps |
|---|---:|---:|---:|---:|
| 0 | 0–20,280 | 17,371 | | |
| 3 | 492–2,187 | 1,474 | 20,504–42,048 | 21,024 |
| 5 | 0–36 | 35 | | |
| 6 | 0–74,204 | 56,168 | | |
| 14 | 36–471 | 267 | 2,187–134,598 | 97,840 |
| 17 | 25–134,598 | 81,936 | | |
| 20 | 0–66,268 | 33,134 | | |

Read these intervals with excluded left endpoints and included right
endpoints, consistent with the segment definition. At round 2,187 order 3
has just delivered its 1,474th expansion. Its slot can serve order 14
from round 2,188. The old 267 steps of order 14 and the old 1,474 of
order 3 cannot count toward either new proof. Order 3 starts again after
order 0 retires. There is no assumption that a graph runs to the end of
the timetable.

### How much work must be repeated?

Measure duplication on the whole timetable, before stopping individual
graphs. For each order take the sum of its attempt lengths minus their
maximum and sum across orders. This counts repeated prefix expansions
under deterministic identical traversals. It does not count bytes or
predict the average work before the first proof. The timetable above
repeats **1,741** expansions.

Even with no limit on workers or fixed orders, five backup slots require
at least 267 repeats. Take the twelve graphs in the checker. The same
interval packing enumeration as above considers every assignment to root
attempts. A partial assignment with more than 266 repeated steps cannot
extend to a solution since enlarging an attempt or adding another never
decreases the total minus the maximum. All branches fail in 253 states.
The verification uses the complete 32-order library for this bound.

### Why 1,740 cannot suffice at the three minima

[Four small obstructions](joint-lower.json) · [Enumeration](../../../../../scripts/pbqp_joint_cuts.py) · [Discovery run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52256189042)

Now impose **all three limits together**. Seven disjoint eligibility sets
force one fixed order from each set. Requiring coverage of the entire
collection leaves exactly four menus. For each menu the archive gives
a short list of graphs. On the list, assign one winner per graph.
Choose any eligible order and any one of its existing attempts or start
a new one. There is no prescribed number of attempts. Eliminate a
dominated obligation only within a single attempt. A longer prefix due
no later implies the shorter one.

| Seven backups | Partial assignments checked with a budget of 1,740 |
|---|---:|
| 0, 3, 5, 6, 14, 17, 20 | 130 |
| 0, 3, 5, 11, 14, 17, 20 | 32 |
| 0, 3, 6, 14, 15, 17, 20 | 256 |
| 0, 3, 6, 14, 17, 20, 22 | 224 |

For each partial assignment apply three necessary conditions.

1. Charge duplicate steps as above after trimming each attempt to its
   longest assigned prefix. This can only decrease repeated work.
2. Compact the attempts into five storage lanes and test packing in
   deadline order. Pauses can be removed within each live interval.
3. At each assigned deadline T, an obligation for w steps by d forces
   at least max(0, w − max(0, d − T)) steps by T. Take the maximum per
   attempt and sum over attempts, including discarded ones. This must
   fit in 4T backup slots.

Every branch violates at least one test. No sufficiency assumption is
needed. The same assignments must pass all tests. The 1,741-step upper
bound therefore matches. More workers or a larger library could change
the price. No claim concerns allocation overhead or end-to-end speedup.

Run check 11 of the offline archive or from the repository root run

```sh
d=reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs
python3 -B -S scripts/pbqp_eviction_check.py "$d/eviction.json" "$d/joint-lower.json"
```

The constructors are separate. The [timetable search](../../../../../scripts/pbqp_eviction.py)
uses two attempt slots per order and a restricted grid of switching times.
The [witness search](../../../../../scripts/pbqp_longest.py) relaxes storage
for shorter attempts. These restrictions do not enter the replay.
A timeout or failure of a particular grid is inconclusive.

### When does restarting actually delay a proof?

[First proof records](stops.json) · [Replay](../../../../../scripts/pbqp_stopping.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52257824592)

For any feasible timetable with eight rules, six live states and five
workers, keep every expansion slot unchanged. Preserve one backup
order j across its discards. This needs at most one extra state.
The maximum number of rounds saved over all choices of j and input graph
is at least **1,474**. The archived timetable attains this minimum.
The bound concerns this fixed-slot comparison, with no replanning.

**Proof.** Pick one first winner per graph. Trim each attempt to its last
winning prefix and drop empty attempts. The original deadlines still hold.
For a given order, these positive lengths increase in chronological order.
Otherwise an earlier attempt would already have solved a later winner.
Its repeated work is therefore the sum of all but the last length.

Pick a graph won by that last attempt. Retaining progress in the original
slots accumulates at least that many extra steps before this attempt.
Because the order advances at most once per round, the same proof is
available at least that many rounds earlier. Distinct orders charge
distinct winning graphs. Retaining all progress therefore saves at least
the sum of the trimmed repeated work over the dataset. Preserving just
one order suffices for the largest individual saving.

Use the same four graph subsets as above, now permitting up to 1,473
repeats **per order** regardless of their sum. The respective assignment
searches end in 107, 46, 194 and 148 states without a solution. Some order
must therefore repeat at least 1,474 steps even after trimming to actual
first winners. This proves the claimed lower bound.

**Matching timetable.** The gaps between attempts of orders 3 and 14 do
not overlap, so a single additional state can retain both. The following
comparisons use the same slots as the six-state construction.

| Progress retained | Earlier proofs out of 4,224 | Total rounds saved | Largest saving |
|---|---:|---:|---:|
| Order 3 only | 1 | 1,474 | 1,474 |
| Order 14 only | 34 | 9,730 | 925 |
| Both | 35 | 11,204 | 1,474 |

TAEF1 output 1,022 finishes at round 42,048 with resets and 40,574
with order 3 retained. Pauses can make the saving exceed the number of
discarded steps, as for order 14. While 2,525 graphs reach a repeated step
and 428 incur all 1,741 repeats, only 35 proofs finish later. Overall the
round count changes from 38,853,676 to 38,842,472. On retrospective replay
of the 2,112 generated-calibration graphs, 15 proofs move and both
policies miss 28 deadlines. Neither set of differences is elapsed time.

Check 12 in the archive verifies the bound and all first-proof times.
From the experiment root the command is

```sh
python3 -B -S scripts/pbqp_stopping.py reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/stops.json
```

## Is migration required?

| Recorded inputs | One worker per order | No pauses | Pauses on the same worker | Free migration |
|---|---:|---:|---:|---:|
| TAESD3 | 5 | 5 | 4 | 4 |
| TAEF1 | 8 | 6 | 5 | 5 |
| Both | 8 | 7 | 5 | 5 |

Each entry counts workers with the dedicated volume worker included.
These columns hold different resources fixed. [Pinned schedules](pinned.json)
need no migration to attain the worker minima. The pooled pinned schedule
uses two backup slots per backup worker. We do not assert that this is
the least storage without migration. A restricted attempt using six
permanently assigned orders after a fixed 18-round first run failed
([earlier run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52232662991)).
This restriction does not cover every way to recycle local slots.

## Reproduction

From the repository root with Python 3.12 and assertions enabled, run

```sh
d=reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs
python3 -B scripts/pbqp_joint_check.py "$d"
python3 -B scripts/pbqp_cutoff_check.py "$d/cutoffs.json" "$d/pinned.json" "$d/resident.json"
```

[Environment](environment.txt) · [Recorded checks](replay.txt) · [Workflow](../../../../../.github/workflows/pbqp-order-cutoffs.yml)

To find new schedules, run [interval selection](../../../../../scripts/pbqp_cutoffs.py),
[pinned milestones](../../../../../scripts/pbqp_pinned.py) and
[shared slots](../../../../../scripts/pbqp_resident.py) in that order.
The first model uses optional intervals of unit demand. The second
assigns each order to one worker and bounds the sum of work due on that
worker at each deadline. The third allows migration, bounding both
individual and aggregate progress between consecutive deadlines.
All constructors use OR-Tools CP-SAT with bounded search time.
Alternative feasible schedules and solver timeouts are possible.
The claims rely on the archived witnesses and independent checks.
Revisit these numbers if the menu, counts, deadlines or allowed feedback
change. There are no new calibration inputs in this comparison.
