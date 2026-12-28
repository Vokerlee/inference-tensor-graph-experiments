# Additional orders with the same primary search

[Order experiments](../README.md) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52302186791) · [Driver](../../../../../scripts/pbqp_matched_race.py) · [Native code](../../../../../scripts/pbqp_pivot.cpp)

The original fixed-order races do not contain the volume order.
To separate that difference from the scheduling decision, retain
volume as the first lane. On the same 33 development graphs per
model, select one, two or three distinct backups among 32 fixed
orders in hindsight. Minimize the sum of first proof expansion counts,
breaking ties lexicographically. No time observations enter selection.
The selected order IDs use zero-based indexing.

| Decoder | Backups | Ideal sum | Batch solve | Batch total | Separate solve | Separate total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TAESD3 | None | 456,468 | 1 | 1 | 1 | 1 |
| TAESD3 | 26 | 438,125 | 1.76 | 1.77 | 1.19 | 1.32 |
| TAESD3 | 20, 26 | 433,370 | 1.81 | 2.16 | 1.28 | 1.51 |
| TAESD3 | 17, 20, 26 | 432,348 | 3.41 | 3.10 | 1.50 | 1.78 |
| TAEF1 | None | 363,104 | 1 | 1 | 1 | 1 |
| TAEF1 | 3 | 315,803 | 1.65 | 1.71 | 1.10 | 1.29 |
| TAEF1 | 3, 29 | 296,301 | 1.67 | 2.14 | 1.20 | 1.49 |
| TAEF1 | 3, 11, 29 | 287,363 | 3.12 | 2.93 | 1.39 | 1.76 |

Each timing entry is the median of 21 paired ratios of elapsed time
to volume alone for the same service mode. Smaller is faster.
All three races used more time in every round in both phases. This
is a statement about sums over 33 graphs. An individual graph can
benefit from additional orders.

Batch service passes the graphs together to a queue of four OpenMP
workers. Separate service makes 33 calls, each with a fresh guide.
A single order then runs with one worker. Races use the same four
logical workers as in batch service, with one active search per
lane. The first completed proof cancels other searches of that
graph. Full time includes data preparation, ordering and guide
construction. Solve time includes native invocation, work scheduling,
search, cancellation and result collection. Neither includes the
external comparison of each returned answer with the recorded
reference. Each method uses a fresh preparation in every trial.

Both captures used a Xeon 6975P-C with two cores and two threads
per core. Numerical libraries used one thread. In each mode two
warm-up rounds preceded 21 rounds with shuffled methods and graph
order. Within a round all methods used the same graph permutation.
The measurements are paired within a host and service mode.

For every invocation the driver verified all 30 answer fields,
including the exact assignment and cost. Run
`python3 -B -S scripts/pbqp_matched_check.py` from the repository
root or select check 23 in the PBQP verification archive. This
independently enumerates the possible backup sets, checks the
input identities and recomputes the statistics from the recorded
rounds. The separate timing samples refer to aggregate work over
all 33 calls. They do not measure an individual request percentile.
