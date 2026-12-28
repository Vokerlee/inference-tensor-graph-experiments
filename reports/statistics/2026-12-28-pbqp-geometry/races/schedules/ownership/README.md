# Worker ownership and proof time

[Minimax comparison](../minimax.md) · [Search](../../../../../../scripts/pbqp_owner_optimum.py) · [Recorded optimization](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52309522857)

Keep a volume-order worker. Assign each additional search order to
one worker for its entire life. A worker can interrupt and resume a
search, while the other workers independently run their own lists.
One pair `[j, k]` allocates up to k additional prefix expansions to
order j. Stop at the first proof. Only that proof stops other workers.

| Workers including volume | Free migration | Fixed ownership, achieved | Static |
|---:|---:|---:|---:|
| 4 | 3780/1681 | [27709/12090](owner-4.json) | 53/18 |
| 5 | 4607/2333 | [2840/1421](owner-5.json) | 3645/1466 |
| 6 | 9927/5354 | [239/123](owner-6.json) | 3121/1293 |

Each entry bounds the maximum number of rounds to a proof divided
by the graph-specific minimum over 32 fixed orders on 4,224 inputs.
The two outer columns are proven minima. CP-SAT reported optimal
objectives for four and five workers in the middle column. Six workers
reached the time limit. All three lists were replayed on all inputs.
The search time limit can change the returned solution. Use the
archived lists for timing work.

## Construction

Give graph g a deadline equal to its best fixed-order count times
the candidate ratio, rounded down. Use volume alone if it meets
that deadline. For every other graph choose a winning order. At
each deadline, each worker must have time for the sum, over its
orders, of the largest count required of that order by then. These
conditions suffice. In deadline order, append only the extra work
needed to meet the next milestone on each worker. No synchronization
between workers is needed to follow the lists.

A possible completion ratio has denominator at most the largest
best-order count M among the constrained graphs. Distinct such
fractions differ by at least 1/M². Rounding them up on a grid of
spacing 1/(M²+1) therefore preserves their order. The scripts report
the actual ratios by replay, separately from the solver objective.

With Python 3.12.16 and OR-Tools 9.14.6206, run
`python3 -B scripts/pbqp_owner_optimum.py 4` from the repository root.
Repeat with 5 or 6. The solver limits and values of M apply to the
specific input sets. Search durations are unrelated to inference or
to the runtime of the resulting race.

## Native search records

[Implementation](../../../../../../scripts/pbqp_continuation.cpp) · [Paired repetitions](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52311587453) · [Independent replay](../../../../../../scripts/pbqp_continuation_check.py)

Run `python3 -B scripts/pbqp_continuation_check.py` from the repository root.
The four-worker comparison uses the [stored schedule](owner-4.json) on
the 33 development graphs per decoder. Treat these as development
timings. The ratio certificate covers 4,224 inputs separately. In each trial all completed
searches match the archived assignment, cost and expansion count. A worker
can cancel an incomplete search when a proof is available.

The separate single-thread controls solve all ten orders without cancellation.
In each round the same graphs are visited in shuffled order by all methods.
The code randomizes method order and discards two warm-up rounds. Each record
stores search and native call times in ns, index of the first proof (zero
for a serial call), counted continuation calls, mutable state size in bytes,
and prefix expansions per search. The native call includes initialization of
the bound but excludes Python construction of the triangular guides. These
are measurements of graph search only.
