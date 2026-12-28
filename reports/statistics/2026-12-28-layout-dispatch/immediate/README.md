# Selecting precision modes that allow immediate execution

[Controller design](../README.md) · [One shared repertoire](../alphabets.md) · [Measured prices](../../2026-12-28-layout-lookahead/replay) · [Synthesis](../synthesis.json) · [Conflicts](../feedback.json) · [Inference](replay.json) · [Changing prices](switching.json)

A controller reads a block input before choosing the precision of its
products. It cannot generally read the next block's input yet. We design
the permitted requests so that kernel selection can commit to the current
output layout with no future requests. The objective counts legal precision
plans. It does not measure throughput, accuracy or the number of kernels.

## Interface

The three low bits of a ResMLP mask select INT8 for token mixing,
channel expansion and projection. Zero requests FP32. Twelve nonempty
sets, one per block, permit every combination of their members.
We maximize the product of their sizes subject to exact dispatch
on sixteen known tables. Each table may use a different policy.

| Permitted restrictions | Maximum number of plans |
|---|---:|
| Fix some flags to FP32, leave the rest independent | 8,192 |
| Fix some flags to INT8, leave the rest independent | 33,554,432 |
| Fix any flags to either precision, leave the rest independent | 33,554,432 |
| Allow arbitrary combinations within each block | 2,418,647,040 |

One optimal independent policy fixes only the first eleven projections
to INT8, forcing output layout zero. This also works for other prices
with the same layout constraints. The last projection may vary because
the final conversion has a known price.

One optimal set policy permits masks 2 to 7 at blocks 1 to 11,
except that block 4 also excludes 3. Block 12 permits all eight.
Thus at least one channel product in each nonfinal block uses INT8.
The policy drops the all-FP32 plan. It retains about 3.52% of all
68,719,476,736 plans. The comparison with independent controls uses
the same requirement of immediate optimal dispatch. Allowing all plans
and waiting changes the problem.

## Two proofs of optimality

1. [Synthesis](../../../../scripts/layout_synthesis.py) propagates the
   attainable endpoints of the remaining cost difference and the two
   possible starting layouts from which every suffix can be handled
   immediately. It retains the largest product for identical states.
   An interval contained in another and a superset of usable layouts
   allow every earlier choice the other state allows.
2. [An independent upper bound](../../../../scripts/layout_conflict_bound.py)
   retains literal sets of future prices. For every attainable prefix
   price pair it rejects opposite forced exits, then propagates rejection
   back through every allowed request. It uses no interval or dominance
   reduction. Eight of the sixteen tables already impose both upper bounds
   for the last two rows. A separate [support test](../../../../scripts/layout_feedback.py)
   finds the first two maxima by hitting the union of changes in each
   conflicting pair of words.

## Current prices only

[Policy](../../../../scripts/layout_immediate.py) · [Changing prices](../../../../scripts/layout_switching.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52321081341)

The same two winning interfaces remain optimal when every block may
independently take its current prices from any of the sixteen profiles
and four additional captures. A constant profile sequence is permitted,
so the original upper bounds still hold. The greedy policy chooses
the cheapest current transition, breaking ties by exit and kernel ID,
and includes restoration on the final block. Over every combination
of allowed masks and current tables its maximum excess is zero.
Over unrestricted masks the excess reaches 545,536 profiled ns.
We propagate the greatest cost difference between greedy and a rival
for each pair of layouts and advance both on the same observation.
The verifier also solves the combined alphabet with a profile and
mask per letter. These are analytical combinations of recorded prices.
No thread change or physical migration cost is modeled.

## Live feedback test

[Code](../../../../scripts/layout_feedback_inference.py) · [Pinned inputs](../../../../.github/workflows/layout-feedback-inference.yml) · [Host](cpu.txt) · [Packages](environment.txt) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52320268246)

On a Xeon 6975P-C, we took two additional price captures with one
thread and two with two threads. The interface was fixed before these
captures. All four passed the same test. For each of twenty tables a
compiled dispatcher executed ResMLP on the same ten images. At each
block, divide the ratio of peak magnitude to RMS of its current input
by the corresponding ratio in one FP32 calibration run. Below 0.9
request 7, above 1.1 request 2, otherwise request 6. This stress
controller produces ten distinct words. Its thresholds exercise
online changes and have no accuracy guarantee.

After execution, an offline planner received the realized word.
All 200 route pairs and finite outputs agreed exactly. Greedy attained
the same profiled cost. These checks do not compare the effects of
different controllers or compare against an FP32 model. Changing
arithmetic could change later requests, so the oracle comparison
always fixes the realized input word.

## Reproduction

In the experiment repository with Python 3.12.16 run the five commands
below. No external packages or weights are required for these checks.
In the extracted layout verification archive use checks 36 to 40.

```sh
d=reports/statistics/2026-12-28-layout-dispatch
python3 -B scripts/layout_feedback.py "$d/feedback.json"
python3 -B scripts/layout_synthesis.py "$d/synthesis.json"
python3 -B scripts/layout_conflict_bound.py
python3 -B scripts/layout_immediate_check.py
python3 -B scripts/layout_switching.py "$d/immediate/switching.json"
```

The live replay requires the separate workflow above. Check 39
reconstructs the requests from recorded ratios, verifies prices and
checks the recorded route and output differences. It does not rerun
inference or derive the image tensors from their digests.
