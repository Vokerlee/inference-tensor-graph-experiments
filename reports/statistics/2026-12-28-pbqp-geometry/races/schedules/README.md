# Can a common schedule replace dedicated search workers?

[Periodic service and event-driven dispatch](service.md)

[Fixed worker counts and optimal worst ratios](minimax.md)

[Fixed portfolios](../coverage/README.md) · [TAESD3](../taesd3/races.json) ·
[TAEF1](../taef1/races.json) · [Schedules and lower certificates](tapes.json) ·
[Independent audit](replay.txt) · [Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52226577111)

## Answer

For each decoder, use the same schedule on every graph. Stop at the
first proof. Require it by twice the minimum number of expansions
among the 32 fixed orders on **that** graph. Keep this reference when
adding the graph-dependent volume order. Each worker can perform
one expansion per round. Each order has only one serial search state.
Pause and resume an order on any worker for free.

| Solver menu and scheduling rule | TAESD3 | TAEF1 |
|---|---:|---:|
| Fixed library, one worker per selected order | 14 | 18 |
| Fixed library, arbitrary pauses and migration | ≥7 | ≥9 |
| Also allow volume, one worker per selected order | 5 | 8 |
| Also allow volume, arbitrary pauses and migration | **4** | **5** |

Only the second row gives lower bounds without matching schedules.
One five-worker schedule covers **both** collections of 2,112 graphs.
It is fitted jointly. It has no information about the identity or
difficulty of the graph during execution. Computing volume from each
graph is still required. Schedules use no partial progress observations.
They cannot split a search state or exchange incumbents.

## Why fewer workers fail

Let D be the deadline for a graph and W its work for order j.
At time T the order must have received at least
max(0, W − max(0, D − T)) rounds if it is to prove the result by D.
Ignore W > D. Give each graph a nonnegative weight. For every order
and every integer k, add the weights of graphs for which this order
could meet the deadline after k rounds of service by T. Require this
sum to be at most k. Checking the distinct service thresholds suffices.

Assign each graph to a successful order. Since the schedule up to
completion is the same prefix of one tape, the assigned graphs charge
that order at most its service by T. Thus **all weights sum to at most
the worker count times T**. This argument also applies if volume
can pause. It does not force any particular placement of that order.

| Collection | T | Total weight with volume eligible | Capacity of one fewer worker |
|---|---:|---:|---:|
| TAESD3 | 8,438 | 28,817 | 25,314 |
| TAEF1 | 7,306 | 30,710 | 29,224 |

The TAEF1 obstruction also applies to the pooled case. Without volume,
at T = 40,000 the respective weights are 259,238.5 and 324,800.
The optimizer samples constraints when seeking lower bounds.
The verifier checks every positive weight against the raw counts
using only integer arithmetic. Omitted graphs have weight zero.

## How to build and read a schedule

Keep volume on one worker. For the 89 and 76 missed deadlines, select
one qualifying fixed order per graph. At successive deadlines track
each order's cumulative service. It may grow by at most the interval
length, with total growth at most that length times the backup count.
Require the selected order to receive its full count by the deadline.
Minimize the number of backups. The program uses a mixed integer
model with continuous service and binary witness choices.

For chosen witnesses, require only the increases in the largest
count for an order up to each deadline. Send each increase through
a network to its own or earlier time intervals. Arcs from an order
to an interval have the interval length as capacity. Aggregate interval
capacity is the number of backups times that length. A feasible service
plan supplies a flow, and integer capacities admit an integer flow.
Pack each interval in lane order, continuing across a lane boundary.
The pieces of any split order cannot overlap because its total length
fits one lane. Entries in the JSON file are half-open intervals
[start, end, order ID]. Unlisted time is idle. Stop when any proof
finishes. The verifier checks lane and state exclusivity, then replays
the individual service thresholds for every input.

The jointly fitted schedule contains 208 segments across four backup
lanes and uses nine fixed orders plus volume. Its first proof arrives
earlier than volume alone on 439 graphs. This is an ideal latency
guarantee on recorded counts. It excludes setup, variable expansion
cost, scheduling and state movement. It neither predicts elapsed
speedup nor justifies racing every graph in a throughput-oriented batch.

## Reproduce

From the experiment root the first command needs only Python 3.12.
The second additionally uses [the recorded packages](environment.txt).
Solver ties can yield different valid schedules. Verify any new file
directly.

```sh
python3 -B scripts/pbqp_tape_check.py reports/statistics/2026-12-28-pbqp-geometry/races/schedules/tapes.json
python3 -B scripts/pbqp_tapes.py
python3 -B scripts/pbqp_tape_check.py tapes.json
```

[Constructor](../../../../../scripts/pbqp_tapes.py) ·
[Verifier](../../../../../scripts/pbqp_tape_check.py) ·
[Workflow](../../../../../.github/workflows/pbqp-order-tapes.yml)

## Backup searches at the end of a queue

[Per-layer bounds](backup.json) · [Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52413135084)

An idle worker can try a different vertex order on a graph that is
still running. This experiment bounds the opportunity before paying for
extra setup or synchronization. Use it for an unchanged channel-order
queue, with one volume search per filter, 64 filters per layer and no
speculation before the first idle worker. Orders run independently.
Subtree splitting and sharing a better incumbent are different policies.

For each layer schedule every fresh graph on the first free worker.
Break ties by worker index. Write F_i for the time at which worker i
would finish its last graph, in prefix expansions. The first idle
instant is T = min F_i. Let b_i be the fewest expansions among all 32
backup orders on that graph. A backup starting at T cannot finish
before T + b_i. The maximum over i of min(F_i, T + b_i) therefore
lower-bounds the time of any such race. Unlimited spare workers and
advance knowledge of the best order attain it. Targeting only one
graph in hindsight gives a feasible upper bound on the best completion
time with one spare. No such advance knowledge is assumed at deployment.

| Workers | TAESD3 | TAEF1 |
|---:|---:|---:|
| 2 | 0.91% | 0.39% |
| 4 | 3.11% | 1.52% |
| 8 | 7.26% | 7.66% |
| 16 | 12.40% | 21.04% |

The entries are upper bounds on the fraction of total rounds saved by
these extra orders, summing 33 layer makespans before dividing. On four
workers, even the unlimited oracle helps on only 10 and 8 layers. One
spare with advance knowledge attains the unlimited bound on all 66.
This result explains why implementing more backup capacity for this queue
would have little room to help at four workers. It says nothing about
the time of a physical expansion. Check 31 also reports static cyclic
assignment and an ideal division of the unchanged primary work.

    python -B -S scripts/pbqp_idle_backup.py reports/statistics/2026-12-28-pbqp-geometry/races/schedules/backup.json
