# Can a fitted PBQP schedule protect unseen inputs?

[Common five-worker schedule](../schedules/README.md) ·
[Constructor](../../../../../scripts/pbqp_frames.py) ·
[Independent verifier](../../../../../scripts/pbqp_frame_check.py) ·
[Certificate](frames.json) · [Replay](replay.txt) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52229767977)

## Main result

Eight dedicated searches including volume suffice for the TAEF1
twofold target. That portfolio can omit the only efficient order on
a new problem. Keep **eight** workers and let them resume paused
searches. Require a single timetable for all graphs. An order can
receive at most one expansion per round. The only feedback is the
first completed proof. Setup, pauses and migration cost no rounds.

The reference m is the least work among the 32 fixed orders on the
particular input. The volume rule computes a separate permutation,
but never changes m. Define a fallback factor R by requiring the
first proof by round R times m on every conceivable vector of 33
positive integer work counts. The schedule cannot see these counts.

| Requirement on the recorded graphs | Smallest whole-number fallback factor |
|---|---:|
| None | 4 |
| First proof by 2m on all 4,224 inputs | **8** |

Both rows use the same eight workers and serial orders. The second
schedule improves the deadline on the calibration set at the cost of
a weaker fallback. The proof of necessity concerns arbitrary counts
in this scheduling model. In particular it need not be possible to
realize every adverse vector as a decoder graph. Neither 4 nor 8 is
a timing measurement.

## The necessary reserve

For every k and every library order j, the schedule must give j at
least k steps by round Rk. Otherwise assign work k to that order and
more than Rk to every other search, including volume. This condition
also suffices by taking k = m. Without any calibration constraints,
32 first steps require at least four rounds and a repeating four-round
cycle attains the bound.

Suppose R = 7. By round T = 7,306 each fixed order must have received
at least floor(T/7) = 1,043 steps. These 33,376 steps are already
committed, leaving 25,072 out of the available 58,448.

For a graph with deadline D = 2m, discard orders requiring work W > D.
By T, a remaining order needs at least W − max(0, D − T) steps.
Subtract the reserve for fixed orders and zero for volume. Clamp at
zero. This gives the extra service threshold for that graph and order.

Give the graphs the nonnegative weights in `lower.weights`, divided
by `lower.scale`. The verifier checks the following inequalities
against the original counts. For each of the 33 orders and every
threshold k, the sum of weights eligible with k extra steps is at
most k. Assign each graph to one winning order. The total weight
therefore cannot exceed the extra service summed over all orders.
That total weight is **25,604**, exceeding the available 25,072
by 532. This excludes every sevenfold schedule, including schedules
that move or pause volume. A fortiori it excludes any smaller factor.

## A schedule attaining eight

Run volume on one worker. On the other seven, split time into frames
of eight rounds each. Record the cumulative progress of every fixed
order at selected frame boundaries. By the end of frame f, every
order must have received at least f expansions. For the 165 graphs
where volume alone misses its deadline, require at least one fixed
order to finish by the last **complete** frame before or at the deadline.
The [interval flow](../schedules/README.md#how-to-build-and-read-a-schedule)
converts the selected targets to integral per-order amounts. Restricting
which orders may use additional service helps find a witness. This
restriction is absent from the lower bound.

In `batches`, each record gives an ending frame and the service
amounts for the interval since the preceding record. Cycle through
the frames in that interval once per unit of work in increasing
order of order ID. Continue the cycle when the ID changes. This
balances total frame loads to within one. Each order receives either
the floor or the ceiling of its own interval average in each frame.
If this average is at least one, its surplus over the fallback quota
cannot decrease. Otherwise its surplus cannot increase. Nonnegative
surpluses at both ends therefore suffice throughout. Pack each frame
across the seven worker rows, wrapping at the eighth slot. At most
eight units per order fit without simultaneous use of a search state.

The independent program expands all 24,460 frames, checks every
round for duplicate service and verifies every recorded deadline.
After this finite prefix, repeat a frame giving each library order
one expansion. The fallback holds indefinitely. The timetable is
fitted jointly on the two recorded cohorts. Its twofold guarantee
does not extend to an arbitrary input.

## Reproduction

The first command requires only Python 3.12 and the archived files.
The constructor additionally uses the [recorded packages](environment.txt).
Search time limits apply only to finding candidates. The lower bound
is proved by weights, never by failure to find a schedule.

```sh
python3 -B scripts/pbqp_frame_check.py reports/statistics/2026-12-28-pbqp-geometry/races/fallback/frames.json
python3 -B scripts/pbqp_frames.py
python3 -B scripts/pbqp_frame_check.py frames.json
```

[Hosted workflow](../../../../../.github/workflows/pbqp-order-frames.yml)
