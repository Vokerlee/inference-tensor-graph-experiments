# Which decisions can delay completion after a release barrier?

[Additive preview](../README.md) · [Earlier first launch calculation](../README.md#when-to-launch-the-first-kernel) · [Input prices](../../2026-12-28-layout-lookahead/replay) · [Results](calendar.json) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52235821972)

Knowing how far to read to minimize total kernel cost does not determine
which flags to request to minimize finish time. A release barrier can
absorb the cost of a more expensive prefix that leaves a better layout
for the last kernel. In ResMLP 1 A this changes the answer from no
preview to two particular raw flags one block early.

## Model

Block i cannot start before time a(i), with nondecreasing times and
a(1) = 0. Its precision request is revealed at that time. The oracle
knows the whole word in advance and obeys the **same launch barriers**.
A preview reveals information without lifting a barrier. Blocks run
serially with the recorded additive durations, including transpositions.
The final conversion has no additional barrier. A deterministic dispatcher
minimizes the worst excess finish time over the oracle on the same word.
Release times are exogenous, independent of both input and chosen path.
All times below are integer nanoseconds. The periods are hypothetical.
There are no new timings of controllers, kernels or models.

## Exact result for separated releases

Let every release gap cover the longest transition before the final
block. At the penultimate block the set F of reachable exit layouts
for the given mask must be independent of the entry layout. For a fixed
prefix and any early flags let Z be the possible final masks. Let V(f,z)
include the final block and restoration starting in layout f. Compute

    r(F,Z) = min over f in F of max over z in Z of
             [V(f,z) − min over y in F of V(y,z)].

The oracle can arrive at every release on time and pick the best
penultimate exit with knowledge of z. The dispatcher can launch at
each barrier and pick the minimax exit, so the maximum r is an upper
bound. For a maximizing prefix, a penultimate launch before the final
barrier must take one common exit and incurs at least r in the worst
case. Waiting to see the last request costs at least the shortest
penultimate duration above the oracle. If that duration is at least r,
the upper bound is exact. The verifier checks this inequality for
every reported optimum. Every prefix class is represented by its
penultimate mask and its revealed final flags for the unrestricted
product alphabet.

| Profile | Sufficient gap | Worst loss without preview | Minimum subset of final flags needed early |
|---|---:|---:|---|
| ResMLP 1 A | 3,781,451 | 42,907 | token mixing and channel expansion |
| ResMLP 1 B | 3,765,063 | 39,783 | token mixing |
| ResMLP 2 A | 2,082,443 | 36,852 | token mixing |
| ResMLP 2 B | 2,252,427 | 43,135 | token mixing |
| MobileNetV2 1 A | 1,518,734 | 0 | none |
| MobileNetV2 1 B | 1,667,388 | 0 | none |
| MobileNetV2 2 A | 805,770 | 0 | none |
| MobileNetV2 2 B | 889,507 | 0 | none |

These figures cover all 2^36 or 2^32 words of the respective network.
A sufficient gap is not claimed to be a minimum. A fixed subset of
the original mask bits is disclosed before the penultimate decision.
A producer able to compute a new binary hint could instead name a
preferred exit directly for two layouts. In the JSON, flags keys are
bit masks describing which positions were disclosed. The values are
the remaining worst losses.

For 1 A, penultimate mask zero admits both layouts. Last masks 7 and 6
force opposite exits, with penalties 43,265 and 42,907. Waiting costs
at least 3,473,161. Disclosing only token mixing still leaves a conflict.
Disclosing token mixing and expansion resolves all conflicts. Contrast
[the additive schedule](../advance/README.md), where 1 A requires no
preview and 1 B requires an early token flag at block **five**.

## Completion deadlines for arbitrary calendars

Store the allowed words in a prefix tree. Let i count completed blocks
and u denote k observed requests, k at least i. For a candidate excess B,
D(i,p,u) is the latest time a worker in layout p can be free and still
guarantee the bound on all completions. A finite threshold permits every
earlier time from a(k) onward. Earlier availability allows idling.

1. At i = n use the oracle finish time for u plus B minus the terminal
   conversion from p.
2. If i < k, a launch to layout f with duration c permits times through
   D(i+1,f,u) − c. Maximize over admissible kernels.
3. If k < n, the next request can be read at the later of current time
   and a(k+1). Take the minimum child threshold over all possible letters.
   Every finite child threshold already covers a(k+1).
4. Take the larger available threshold. Replace a value below a(k) by
   infeasibility. Use zero for the empty prefix's release.

A decision between consecutive releases gets no additional information
by waiting for only part of the interval. Launching earlier cannot hurt.
These alternatives are exhaustive, so backward induction proves the test.
Search B between zero and the last release. Waiting that long and then
replaying the oracle path gives a valid upper bound. The tree can grow
exponentially. This calculation is for finite workload sets.

For the arbitrary-period sweep only, permit at most one precision bit
change from all FP32. We use 37 ResMLP or 33 MobileNetV2 words. At
10,000 ns per request, the two-thread ResMLP B optimum is 15,048 ns.
For ResMLP 2 A the loss reaches 38,992 ns at a period of 1,041,221 ns
and falls to 36,852 ns at 2,082,443 ns. Slower arrivals need not increase
the excess relative to an oracle subject to those same later releases.

## Verification

Run the following from the experiment repository with Python 3.12.

```sh
python3 -B -S scripts/layout_calendar_test.py
cmp calendar.json reports/statistics/2026-12-28-layout-dispatch/calendar/calendar.json
```

[Deadline solver](../../../../scripts/layout_calendar.py) · [Independent forward game](../../../../scripts/layout_calendar_test.py) · [Workflow](../../../../.github/workflows/layout-calendar.yml)

The checks cover 500 small random games with two or three layouts, ten
release choices on a two-block example, and 120 additional games testing
the separated-release formula. The finite sweep agrees with the previous
first-launch envelope whenever all requests arrive within the shortest
first block. Measurements do not validate the exogenous controller
assumption. Recompute the game for changing prices, correlations between
arrival times and symbols, or a request that needs a pending output.
