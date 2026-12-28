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
| Discard and start again | **6** | 6 workers without pauses |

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

The two rows make **different** commitments about the worker count.
[An additional search](../../../../../scripts/pbqp_recompute.py)
tested [twelve restricted patterns](recompute.json) for combining
five workers with six states. Each specifies a succession of live
orders with variable handoff times up to round 8,500. Inside a phase,
divide at deadlines and assign each live attempt at most the interval
length, with at most four times that length in total. Progress resets
after discard. Previously completed proofs stay valid. All twelve
patterns were infeasible. [The check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52244626382)
replayed the two feasible endpoints. Joint feasibility beyond the
restricted patterns is open.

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
