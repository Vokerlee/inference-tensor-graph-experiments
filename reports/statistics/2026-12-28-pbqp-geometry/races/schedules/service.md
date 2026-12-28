# Sensitivity to the cost of dispatch

[Five-worker comparison](minimax.md) · [Common schedules](README.md) · [Periodic certificates](frames.json) · [Event replay](event.json)

The same 4,224 inputs must finish by twice their own best expansion
count among 32 fixed orders. One worker follows volume continuously.
Four backup workers share serial states and pay integer charges in units
of one idealized expansion. Neither thresholds nor counts are CPU times.
Migration, state storage and detection of a first proof are free.

## Periodic dispatch

Each frame costs s rounds of service followed by Q expansions on one
order per active worker. This includes first and repeated visits.
A proof stops immediately. Given a graph deadline D and a search
of w expansions, the last of k = ceil(w/Q) visits must be in frame
floor((D + kQ − w)/(Q + s)) or earlier, counting from one.
The subtraction accounts for the unused tail of the final visit.

| Q, powers of two only | Maximum s | Verification |
|---|---:|---|
| 1 through 64 | 0 | All seven have separate witnesses |
| 128 | 1 | At 2, the demands of 17 graphs exceed 224 slots by frame 56 |
| 256 | 0 | At 1, 26 graphs exclude all assignments at cuts 3, 13 and 28 |
| 512 through 8,192 | infeasible | All five fail even without service cost |

For each row [check 17](../../../../../scripts/pbqp_batched_service_check.py)
reconstructs the upper schedule when one exists. It checks all first
proofs, at most four visits per frame, and one visit per order in a frame.
To exclude the next fee it enumerates possible winners on a subset.
At each cut it grants each order all remaining frames up to the
corresponding deadline, including any partial frame. It rounds the
unsatisfied demand up to complete earlier visits. The largest demand
assigned to an order must be met and some cut exceeds capacity in every
assignment. The verifier uses only integers and the Python standard
library. [Replay results](service.json) and [hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52285462334).

## Event-driven dispatch

Use the Q = 128, s = 1 upper certificate. Keep an order on its previous
worker when available. Assign other orders by ascending ID to the lowest
free worker. Freeze both the sequence of visits on each worker and the
sequence on each search state. Start each visit as soon as both predecessors
finish and the applicable fee is paid. Induction on the original frame
order shows that every visit starts as early as these sequences permit.

| Charged visits | Largest feasible charge | Missed deadlines at one more |
|---|---:|---:|
| Every visit | 1 | 3 |
| Every visit except the first per worker | 1 | 3 |
| First visit and every change of order | 5 | 1 |
| Changes of order only | 16 | 2 |

The last row counts 175 changes before stopping on any individual
graph. The upper and lower boundaries hold for these sequences only.
The schedules are not interchangeable. Charging only changes on the
existing [pinned schedule](../cutoffs/pinned.json) fails already at
one unit. [Retiming two fixed visit templates](switches.json) did
not produce a positive allowance either. The bounded search for an
obstruction for arbitrary visits on these groups was inconclusive.
No necessity of migration follows.

[Check 18](../../../../../scripts/pbqp_service_events_check.py) also
replays the other frame witnesses and computes pairwise exclusions
from compulsory milestones. [Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52286752235).

## Reproduction

From the repository root with Python 3.12 and assertions enabled, run the two commands below.

```sh
r=reports/statistics/2026-12-28-pbqp-geometry/races
python3 -B -S scripts/pbqp_batched_service_check.py "$r/schedules/frames.json" "$r/schedules/service.json"
python3 -B -S scripts/pbqp_service_events_check.py "$r" "$r/schedules/event.json"
```

The optional searches use OR-Tools 9.14.6206. The [periodic search](../../../../../scripts/pbqp_batched_service.py)
and [template search](../../../../../scripts/pbqp_service_events.py)
have separate [frame](frames-environment.txt) and [visit](switches-environment.txt)
environments and [construction](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52285168270) and
[retiming](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52286022558) runs.
The optional [pinned test](../../../../../scripts/pbqp_pinned_price.py)
enumerates interleavings on deadline prefixes up to a per-prefix
branch budget. Failure to find a contradiction is inconclusive.
