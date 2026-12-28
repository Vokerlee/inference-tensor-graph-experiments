# Worker ownership and proof time

[Minimax comparison](../minimax.md) · [Search](../../../../../../scripts/pbqp_owner_optimum.py) · [Recorded optimization](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52309522857)

Keep a volume-order worker. Assign each additional search order to
one worker for its entire life. A worker can interrupt and resume a
search, while the other workers independently run their own lists.
One pair `[j, k]` allocates up to k additional prefix expansions to
order j. Stop at the first proof. Only that proof stops other workers.

| Workers with volume | Free migration | One owner, lower | One owner, achieved | Static |
|---:|---:|---:|---:|---:|
| 4 | 3780/1681 | [27709/12090](lower-4.json) | [27709/12090](owner-4.json) | 53/18 |
| 5 | 4607/2333 | [2840/1421](lower-5.json) | [2840/1421](owner-5.json) | 3645/1466 |
| 6 | 9927/5354 | [15/8](lower-6.json) | [239/123](owner-6.json) | 3121/1293 |

Each entry bounds the maximum number of rounds to a proof divided
by the graph-specific minimum over 32 fixed orders on 4,224 inputs.
The two outer columns are proven minima. The two middle columns
agree for four and five workers. The six-worker optimum remains
between the stated bounds. All three lists were replayed on all inputs.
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

## Independent lower certificates

The lower tests use 65, 65 and 93 graphs. The initial five-worker
witness required 137 graphs and timed out in the independent checker.
Starting at [17 graphs](../minimax.json), [add one violated deadline
at a time](../../../../../../scripts/pbqp_owner_subset.py). This
[run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52315414022)
gave 66 graphs. Volume alone meets the strict deadline on `taef1/438`.
The remaining 65 graphs give the same lower bound as the optimizer.
Only the final subset matters for verification.

Replace all deadlines by the ceiling of the product minus one to
test strict improvement. For each graph still needing a backup,
branch on its winning order and worker. Retain the cumulative
requirements at all deadlines, taking a maximum for each order
before summing. Reject any overloaded worker. The only omitted
workers are interchangeable empty ones. When one choice is already
implied by earlier assignments, the row can be removed.

Run from the root with a C++20 compiler and Python 3.12.16.
No optimizer is needed for either bound.

```sh
g++ -std=c++20 -O3 scripts/pbqp_owner_proof.cpp -o proof
python3 -B scripts/pbqp_owner_proof.py
```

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

The native comparison retains the schedule and changes the execution
of its depth-first searches. With recursive calls between interruptions,
the median paired ratios of explicit-stack to recursive time were
2.302 and 2.886 in search, 1.500 and 1.561 within the native call.
The worker-local program still lost to a single volume search in every
paired round on both decoders. This experiment separates two questions.
Preserving a search can be inexpensive when suspensions are rare.
Reducing the worst number of expansions on the optimization inputs
does not ensure lower total time on the development inputs.
