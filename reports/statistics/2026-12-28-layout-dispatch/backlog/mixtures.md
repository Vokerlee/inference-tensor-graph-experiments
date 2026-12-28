# Optimal decisions under blockwise price changes

[Known profiles](prices.md) · [Capture series](../chronology/README.md) · [Explicit sets](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52304749230) · [Bit sets](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52305647662) · [Verifier](../../../../scripts/layout_mixture_check.py)

## Scope

At each block select a complete transition table independently from
the allowed captures of that block. The last table includes the
restoration costs of its capture. Keep all precision requests legal.
These combinations are a stress test of the additive model. A table
change incurs no setup cost. We did not observe a processor changing
state at these rates or measure such a runtime.

A reference dispatcher knows the entire sequence of tables. It sees
requests only as they arrive. A second dispatcher knows the tables
through j+k when it reads request j. For every choice of tables and
requests we require the second dispatcher to achieve optimal cost and
commit exactly as early as the reference. The number k counts unseen
blocks with known prices, independently of any request lookahead.

## Results

The per-cut digits below are the least additional price depths, in
order after requests 1 through 11. The source count is per block.

| ResMLP sources | Per block | Proper cuts |
| --- | ---: | --- |
| Original, one thread | 2 | 00000000000 |
| Original, two threads | 2 | 00000000000 |
| Original, both | 4 | 01000000000 |
| Later, one thread | 6 | 00000000000 |
| Later, two threads | 6 | 00011110000 |
| Later, both | 12 | 00111111101 |
| All, one thread | 8 | 00000000000 |
| All, two threads | 8 | 01111111111 |
| All captures | 16 | 01111111111 |

All 15 proper cuts of MobileNetV2 require zero for each of the
same nine source combinations. Zero here permits using the known
family of remaining tables. The comparator at zero in
[the earlier test](prices.md) instead allows arbitrary prices at
the current boundary. Restricting the admissible future changes
the problem.

## A decision that needs the next prices

Use the six later two-thread captures of ResMLP on the same EPYC 7763.
Number captures from zero. The first four blocks use sources 0, 0,
0 and 4 and request FP32 throughout. The accumulated price of layout
zero minus that of layout one is −99,739 ns. All blocks beyond the
fifth use source zero. The fifth table alone changes.

| Source at block five | Minimum future price difference | Maximum | Earliest action after four requests |
| --- | ---: | ---: | --- |
| 4 | −51,226 | 51,066 | Commit layout zero |
| 3 | −105,028 | 92,724 | Wait |

The future difference is the cost from layout one minus that from
layout zero. In the first row the prefix difference is below both
extremes. In the second it is strictly between them. The dispatcher
cannot match both release times unless it can distinguish these
two price sequences. This witness uses only records from the same
host and thread count.

## Verification

The [explicit run](enumeration.json) retained one history per distinct
prefix price difference. The [packed run](mixtures.json) used one bit
per reachable integer difference in both orientations. Applying a
two-layout transition to a finite difference is a shifted identity
or reflection with saturation, possibly constant. Missing layouts
are handled separately. There were up to 434,603 reachable finite
differences at one cut. The integer range controls memory use.

At an observed price horizon collect all attainable endpoint pairs
of the future premium, one pair per possible price suffix. For a
prefix gap t and endpoints l and u, layout zero works if t ≤ l and
layout one works if t ≥ u. If every pair forces a wait, the local
decision is to wait. If one exit works for the entire collection,
that exit can be released. Otherwise two suffixes witness a conflict.
Equal collections can be merged because prepending a known table
transforms each interval by the same recurrence.

Check 34 in the layout archive reproduces the bit-set version and
compares both runs. It verifies all witnesses independently and
checks 120 small games by direct enumeration of prices, requests
and paths. In the JSON records the two low bits of `safe` indicate
eligible current exits. A value of zero means that the dispatcher
must wait. Distinct witnesses for the same cut are allowed.
