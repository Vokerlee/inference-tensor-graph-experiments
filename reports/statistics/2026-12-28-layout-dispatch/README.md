# Kernel Dispatch for Neural Network Inference with Limited Precision Lookahead

[**Four-network comparison**](transfer/README.md) · Test full and partial INT8,
BF16 and FP32. More choices increased the cost of missing information
on two profiles without changing the exact preview within a capture.
Removing irrelevant tests helped on one of four backbones. Static
execution was faster where per-input precision limits could be ignored.

Choose the information available to the runtime before reading the results.
The dispatchers optimize the sum of measured prices for the realized
precision plan. Accuracy of the precision choice is outside this objective.

| Situation | Finding | Evidence |
|---|---|---|
| A measured activation may veto INT8. | Compare costs on each realized plan and validation accuracy across controllers. | [Labeled decisions and wall times](labeled/README.md), check 45 |
| FP32 must remain available after every choice. | Conditional menus preserve both uniform plans on all 20 fixed profiles. Five profiles rule out that combination with independent menus. | [Worked example and packed tables](recovery/README.md), checks 41–44 |
| The next activation is unavailable. | Dependencies within blocks admit 2,418,647,040 plans with immediate optimal dispatch. Independent precision flags admit at most 33,554,432. | [Optimal sets and 200 paired executions](immediate/README.md), checks 36–40 |
| The controller can supply two future requests. | With both uniform masks mandatory, the largest common ResMLP set is 0, 3, 5 and 7. | [Five conflicting pairs and a feasible policy](alphabets.md), check 35 |
| The controller already knows the word. | Six extra bits remove preview on the original two-thread ResMLP profiles. | [Initial messages](advice/README.md), checks 10–13 |
| The controller may recode every request. | One extra bit reduces the initial read from 12 to 6 and 11 to 7 bits on those profiles. | [37-bit transmission](advice/source/clustered/README.md), checks 28–31 |

Check numbers refer to the [offline verification archive](../../../docs/verification-archives.md).
The first two rows constrain which plans are legal. The last two preserve
all plans. None of the counts measures inference speed.

## Related checks

**Requests and release times**

- [Which precision flags must arrive early?](advance/README.md)
- [Live controller and change budgets](#when-does-a-small-number-of-precision-changes-force-a-wait)
- [Pending outputs and restricted controllers](#how-much-work-can-remain-in-the-queue)
- [When to launch the first kernel](#when-to-launch-the-first-kernel)
- [When can release barriers change the answer?](calendar/README.md)

**Profile information and transfer**

- [What timing drift can preview tolerate?](drift/README.md)
- [Chronological test on later captures](chronology/README.md)
- [Run a controller without profile feedback](controllers/README.md)
- [Can one weighted planner match both price profiles?](mixtures/README.md)
- [When can preview compensate for a hidden profile?](hidden/README.md)

**Execution records**

- [Profiles and replay](../2026-12-28-layout-lookahead/README.md)
- [Cut witnesses](cuts.json) · [Delay counts](earliest.json)
- [Native timings](native) · [Tables](native/tables.json)

## Finding

For binary layouts a correct dispatcher can commit as soon as one
transition minimizes cost for every continuation of the observed masks.
The requirement is exact minimum total profiled time for every word,
including words outside any calibration policy. Each block must at least
receive its own mask. Previously read masks remain available.

At a cut, each completion admits one or both layouts on shortest paths.
Two completions forcing opposite layouts prevent any earlier decision.
Conversely the current chosen prefix is shortest for its endpoint and
extends to an optimum for every remaining completion. Consider the set
of next layouts it can reach by a shortest prefix. This set intersects
each completion's optimal layout set. If all those sets intersect each
other, these nonempty subsets of a **two-element** set have a common
layout, reachable from the chosen prefix. Commit to it and repeat.
Ties cannot force more observations at later cuts. With three layouts
the sets {0,1}, {1,2}, {0,2} break the intersection argument.

The [adaptive census](../../../scripts/layout_earliest.py) evaluates both
endpoints of the attainable continuation cost difference. If the decision
is ambiguous it branches on the next mask. Equal incoming layout, unread
portion of the observed word and peak delay merge at a given block.
Counts represent distinct prefixes. At a cut multiply by the number of
still unseen tails to count complete words. This procedure can be
exponential in a long ambiguous window.

## Scope of the delay

For ResMLP-12 with two threads only 201,326,592 and 134,217,728 of
68,719,476,736 words force a peak of three future masks in the two
captures respectively. These are counts, not a workload distribution.
In the first capture the two words in [the certificate](cuts.json)
agree for nine blocks yet require opposite layouts at block seven.
MobileNetV2 never needs an extra mask under any captured table.

The [independent conflict check](../../../scripts/layout_cuts.py)
also agrees with direct finite games on 320 small examples.
An independent all-prefix intersection check on 384 additional chains
covers 16,128 words, missing transitions and ties. It checks every
decision time and final cost for both tie orders.

## Native dispatch

The [compiler](../../../scripts/layout_compile.py) collapses equal
leaves and shares identical subtrees of the fixed-window policy. It
compares every defined entry with the uncompressed table. The packed
format uses two-byte codes, including roots. The dense table uses one
byte per slot. The two depth-three tables shrink from 74,896 bytes
to 544 and 496 bytes. At depth zero the dense encoding is smaller.

The [C++ comparison](../../../scripts/layout_native.cpp) checks the
cost of all three methods on 4,096 seeded words per profile. It times
31 shuffled rounds after five warm-ups. Methods 0, 1 and 2 are backward
dynamic programming with reconstruction, dense, and packed dispatch.
The timing includes writing one kernel per block. It excludes compilation,
input generation, verification and execution of the selected kernels.
Counts of reads in the compressed implementation are separate from the
earliest possible commitment times. The profiler's thread count labels
the input cost table. All dispatch timings use one thread.

## Price of limiting lookahead

For a fixed delay h, [the minimax program](../../../scripts/layout_regret.py)
minimizes the largest additive excess over any allowed request word.
The state contains the current layout, the revealed masks still needed
and the two offline prefix costs normalized by subtracting their minimum.
The adversary extends the visible buffer. The dispatcher takes a cheapest
action including the worst value of its successor. At each step subtract
the change in the offline minimum. At the end subtract the normalized
offline terminal cost. The subtractions telescope to the complete optimum.

| ResMLP profile | Greedy | h=0 | h=1 | h=2 | h=3 |
|---|---:|---:|---:|---:|---:|
| One thread A | 0 | 0 | 0 | 0 | 0 |
| One thread B | 3,689 | 3,689 | 0 | 0 | 0 |
| Two threads A | 217,016 | 183,677 | 34,032 | 16,857 | 0 |
| Two threads B | 188,798 | 170,780 | 12,540 | 5,048 | 0 |

All entries are worst excess costs in the measured **tables**, in ns.
All four MobileNetV2 profiles give zero. After reaching zero, any larger
delay can use the same policy. At depth two the two conflicting pairs
already attain the minimax lower bound. At depth zero the largest
single-cut margins of 37,335 and 36,770 ns understate the actual
worst losses because decisions at several blocks can accumulate costs.
One cannot infer the minimax price directly from a single pair.

The [raw results](regret/regret.json) include one adversarial word and
both routes at each tested horizon. An exhaustive game tree independently
checks all 700 horizon choices on 200 short chains.
[Run and software](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52202433310).

## Reproduction

From the repository root run `python3 -B scripts/layout_summary.py reports/statistics/2026-12-28-layout-dispatch`.
The original runs contain the commands in their workflows.

- [Cut checker](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199155526)
- [Prefix census](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52200508359)
- [Native dispatch](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199899262)

## Can two measurements use the same decisions?

Fix the request sequence and compare the two captures on one host at
one thread count. For a common route, the sum of its two excesses over
the two separate offline optima is nonnegative. Its minimum is the
shortest path under the sum of prices minus the two separate shortest
path costs. This gap is zero exactly when a common optimum exists,
including ties. A positive gap rules out a common optimum even with
unlimited preview. At least one profile must then pay at least half the
gap. The test treats both measured tables as given, not as ground truth
about future runtimes.

We tested two interfaces. A shared layout path allows the runtime to
pick a different kernel per capture on each edge. Add the two prices
after minimizing over kernels within that edge. For fully shared kernel
choices add the raw prices first. Discarding nonwinning kernels before
this addition could remove the best compromise. If every word has a
common optimum, an optimum for the summed table is automatically
optimal in both captures. Apply the original preview test to that table.

For each of the three plans we subtract the lowest reachable price from
its two prefix prices. The triple of resulting vectors determines the
next transition. A shift in the summed planner minus the other two
shifts contributes to the final gap. Keep both extremes of cumulative
gap per state, the multiplicity of the minimum and one maximizing word.
At the exit, only a minimum of zero counts as compatible. At most 15
triples were live at a cut in these runs. This is data dependent.

| Paired captures | Words | Shared layout impossible | Max gap, ns | Shared kernels impossible | Max gap, ns |
|---|---:|---:|---:|---:|---:|
| MobileNetV2, 1 thread | 4,294,967,296 | 0 | 0 | 4,227,858,432 | 6,326 |
| MobileNetV2, 2 threads | 4,294,967,296 | 0 | 0 | 4,160,749,568 | 5,995 |
| ResMLP, 1 thread | 68,719,476,736 | 12,348,030,976 | 212,487 | 47,580,184,576 | 596,934 |
| ResMLP, 2 threads | 68,719,476,736 | 13,263,156,330 | 95,117 | 40,488,907,476 | 349,894 |

These are combinatorial counts. They give no frequency estimate for a
specific workload. A common layout exists on MobileNetV2 even though
most words lack an identical optimal kernel sequence. Its largest summed
penalty stays below 6.4 microseconds. The four recorded requests also
include a real conflict on ResMLP. For budget label 0, sharing layouts
costs a combined 162,333 or 21,560 ns on one or two threads respectively.
For the other three labels the layout gap is zero.

[Exact counts and witnesses](compatibility/compatibility.json) ·
[Environment](compatibility/environment.txt) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52205754576) ·
[Source](https://github.com/Vokerlee/tensor-inference-experiments/blob/571848bb1987f2a83548b2129b747c2b3261a9a9/scripts/layout_compatibility.py)

Run `python3 -B scripts/layout_compatibility.py reports/statistics/2026-12-28-layout-lookahead/replay`
from the experiment repository root. The program checks 250 small pairs
by direct path and request enumeration, then analyzes the archived tables.

## When does a small number of precision changes force a wait?

[Stream one mask at a time](../../../scripts/layout_stream.py) ·
[Streaming tests](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52208620964) ·
[Minimum change counts](exceptions/exceptions.json) ·
[Reproduction](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52209020458)

A known fixed precision word needs no future requests. Now permit an
external controller to change at most B individual product precisions
from a known nominal word. It can choose any positions. This models
a known limit on deviations without assuming where they occur. The
budget is a count of bits in the XOR with the nominal masks. It is
different from the calibration score used to select the nominal words.

For each horizon h we find the least B admitting two words with a common
prefix of length i+h and opposite forced layouts after block i.
Equivalently minimize the larger distance of the two words from the
nominal one, over all such conflicts. Monotonicity in B follows from
inclusion of the sets of allowed words. If no pair exists, the binary
intersection argument applies at every admissible prefix. It therefore
suffices to compute distances to conflicting pairs.

Keep the nearest prefix and suffix for each normalized pair of layout
prices. Equal pairs have identical effects on the sign of the difference
at the cut. For each cut, prefix pair and common visible window, keep
the nearest suffix giving each strict sign. Both words pay the same
distance through the visible window. The more distant suffix determines
the required B. The [program](../../../scripts/layout_exceptions.py)
checks 480 small cases by enumeration and verifies the stored witnesses
by direct path prices.

| ResMLP profile | Nominal record | h = 0 | h = 1 | h = 2 |
|---|---|---:|---:|---:|
| 2 A | 0 | 1 | 1 | 2 |
| 2 B | 0 | 1 | 1 | 1 |
| 2 A | 25 | 3 | 5 | 9 |
| 2 B | 25 | 3 | 5 | 10 |
| 2 A | 50 | 3 | 6 | 9 |
| 2 B | 50 | 3 | 6 | 10 |
| 2 A or B | 100 | 4 | 7 | 10 |

Each entry is the **first** budget at which the stated delay fails.
For one thread only capture B has a conflict, at h = 0. Its thresholds
are 2, 3, 3 and 3. No MobileNetV2 capture has such a conflict.

For profile 2 B compare all FP32 with the word changing only the channel
projection in block 4. The first three masks agree. At cut 1 the two
complete paths constrained to layout 0 or 1 cost 20,453,765 and 20,448,717
ns for all FP32. With the single change they cost 20,173,188 and
20,206,943 ns. The respective penalties for a wrong layout are 5,048
and 33,755 ns. A dispatcher restricted to two future masks must lose
at least 5,048 ns on one word. The unrestricted minimax policy already
guarantees this amount, so the loss is tight even at B = 1. This is
a property of prices in two different precision requests. No comparison
of classification quality between these requests is intended.

### Reproduce a live decision

The following commands require the Python standard library only. Run
from the repository root.

```sh
d=reports/statistics/2026-12-28-layout-lookahead/replay
python3 -B scripts/layout_exceptions.py "$d"
python3 -B scripts/layout_stream_test.py "$d"
python3 -B scripts/layout_stream.py "$d/axis-2-1.json" --model axis --recorded 0
printf '0\n0\n0\n4\n0\n0\n0\n0\n0\n0\n0\n0\n' | python3 -B scripts/layout_stream.py "$d/axis-2-1.json" --model axis
```

The streaming controller guarantees optimality for **all** words. It
does not use a deviation budget. It consumes one mask per line and
prints one JSON object per arrival. An empty actions array means that
no exact decision is safe yet. The final price includes the return
conversion. Blocks and arrivals start at 1. Kernel and layout indices
start at 0. For ResMLP, the three bits indicate INT8 for token mixing,
expansion and projection in order of increasing significance.

The two-stack implementation matched the direct endpoint test at every
decision, including the read position. It attained the offline price on
the five examples and 512 seeded words in each capture, on 300 small
random chains, and on chains up to 100 blocks where no decision can
be made until the last mask. The all-FP32 word reached peak waits of
two and three on profiles 2 A and 2 B. The other three recorded budget
words required no wait. These are checks of decisions, not timings.

## How much work can remain in the queue?

A small change budget can concentrate long waits. On ResMLP 2 B,
134,217,728 out of 68,719,476,736 unrestricted words require a peak
delay of three (about 0.195%). If the controller is allowed at most
one changed bit from all FP32, **28 out of 37** admissible words
still require three future requests. For the same budget around
all INT8, **none of the 37** requires any preview. Profile 2 A has
28 words with delay two and none with delay three around FP32.
The counts describe possible requests, not their measured probabilities.
Each dispatcher knows its own constraint and is optimal for its domain.

### Derivation

After reading request j, compute the shortest prefix price for each of
the two layouts. Subtract the smallest finite price. Record the set
of optimal parent layouts of each destination, including ties. Use the
attainable minimum and maximum suffix premiums to check whether some
continuations force one destination and others force the opposite one.
A tie at either endpoint alone does not force opposite destinations.

- Without a strict reversal, the queue empties. A common optimal
  destination fixes a shortest path to it that works on every suffix.
- With a reversal, at least the current output is unresolved. If the
  parent sets intersect, the shared parent resolves all earlier cuts.
  Exactly one output remains pending.
- Otherwise the parent sets are distinct singletons. The two forced
  outputs require opposite parents. Continue back through every such
  permutation up to the nearest common parent. All earlier unresolved
  decisions survive, and the queue grows by one.

The last case follows because, conditional on the optimal destination,
every shortest prefix to it can be used. Distinct parents transmit the
same ambiguity one cut back. This accounts for ties between different
kernels with the same parent. The queue length after a read is the
delay that the oldest pending output will have incurred by the next
read. Its maximum is precisely the least achievable peak delay.

[The census](../../../scripts/layout_backlog.py) merges prefixes with
equal normalized prices, remaining budget, current queue size and peak.
It sums their multiplicities. For a restricted controller, suffix
endpoints are tabulated by remaining budget before the forward pass.
There is no request-window key. The number of different prices can
still grow exponentially.

### Checks and reproduction

[Recorded counts](backlog/backlog.json) and [host](backlog/environment.txt)
come from [run 52210948964](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52210948964).
The unrestricted two-thread ResMLP cases used at most 35 and 33
simultaneous states, respectively, and 1,800 and 2,256 state-mask
transitions. The counters exclude construction of suffix bounds.
For all eight profiles both the delay histograms and total waits
agree with the original forward policy enumeration. The bounded
cases match the independently computed first failing budgets.

On 350 small cases we compared the histogram and the sum of queue
lengths at each read against exhaustive optimal cut intersections.
As a complexity check, a 1,024-block binary chain that preserves
the first layout until the last request has delay 1,023 for every
word. One state per layer and 2,048 transitions suffice. This is
an analytic stress case, not a network.

```sh
python3 -B scripts/layout_backlog.py reports/statistics/2026-12-28-layout-lookahead/replay
```

### Live controller under a precision-change constraint

Use the [streaming implementation](../../../scripts/layout_stream.py)
with a declared nominal word and an upper bound on the number of bits
that will change. Both are known before the first mask. Feed the word
that changes only the projection in block four in profile 2 B.

```sh
d=reports/statistics/2026-12-28-layout-lookahead/replay
printf '0\n0\n0\n4\n0\n0\n0\n0\n0\n0\n0\n0\n' |
    python3 -B scripts/layout_stream.py "$d/axis-2-1.json" --model axis --nominal 0 --budget 1
python3 -B scripts/layout_controller_test.py "$d"
```

The first three lines contain no actions. After mask four the controller
knows the remaining requests must equal their nominal values. A second
changed bit raises an exception before advancing the state. If the
precision source cannot honor its promise, omit both switches from
the start. Previous actions may be incompatible with a later violation.

[Every event](backlog/controller.json) was checked by intersecting
optimal layout sets across the entire admissible input set, independently
of the streaming rule. The check covers four nominal words per profile,
including each unchanged plan, all individual bit changes, every read
and every final cost. A separate check verifies state preservation after
rejecting an inadmissible change. [Run 52213384893](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52213384893)
uses the Python standard library.

## When to launch the first kernel

Allow at most one precision bit to change from a known nominal word.
Requests arrive at nondecreasing times a(0),...,a(n−1), with a(0) = 0.
The final request must arrive no later than the shortest eligible
first-block duration. The controller runs independently of the network.
There is no interference or extra dispatch cost in this model. The
first kernel thus covers any remaining releases even if it starts
immediately. Compare completion time to the additive optimum with
all requests known at zero.

For every j let S(j) contain words agreeing with the nominal plan
through request j (zero based). Compute each word's excess for each
first layout using the cheapest continuation after that layout. Write
r(j) for the smallest worst excess over S(j) when a single layout must
be chosen. The minimax excess including waiting is exactly

```text
min over j of a(j) + r(j).
```

On the nominal path any deterministic rule first launches after some
number j of additional requests. Every word in S(j) follows that same
path up to launch, which proves the lower bound. Conversely, if the
change occurs before or at j, the word is completely determined, so
the first kernel can be chosen optimally as soon as the change appears.
Otherwise use the minimizing layout at j. In either case all subsequent
kernels can use the offline-optimal continuation for the chosen layout.
Waiting between two consecutive arrivals adds cost without information.
This argument uses the one-change promise. It need not hold for two.

### Example from measured kernel costs

Let the interval between consecutive requests be t nanoseconds. In
ResMLP 2 B, at most one change from all FP32 gives three relevant
choices. Waiting for two additional requests costs more than waiting
for one at positive t and leaves the same residual penalty.

| Maximum additional requests before launch | Excess including waiting (ns) | Layout if still nominal |
|---:|---:|---:|
| 0 | 19,805 | 0 |
| 1 | t + 5,048 | 0 |
| 3 | 3t | 1 |

Thus wait for up to three requests below 2,524 ns, one between 2,524
and 14,757 ns, and none above 14,757 ns. Both adjacent options minimize
at each breakpoint. The first-block lower bound is 830,232 ns, so this
example permits t up to 830,232 / 11 ns. These are exact breakpoints
for the recorded price table. They are not measured controller speeds.
At t = 10,000 ns the best worst excess is 15,048 ns, below both immediate
launch (19,805 ns) and waiting for an exact decision (30,000 ns).

On 2 A the corresponding envelope is the smaller of t and 33,094 ns.
The first-block lower bound there is 823,456 ns. On both captures the
three other nominal plans have zero worst launch penalty. All MobileNetV2
and one-thread ResMLP profiles also admit immediate optimal launch under
each tested one-bit constraint. A later cut can still require preview
because the first kernel has time to cover those arrivals.

[Implementation](../../../scripts/layout_launch.py)
· [Recorded lines and exact rational breakpoints](launch/launch.json)
· [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52215052978)

The finite-game control branches on every admissible next mask and
compares launching each legal first kernel with waiting for the next
release. It agrees at the reported breakpoints, half the maximum interval
and the maximum interval for all 32 profile-plan combinations. An additional
420 small chains use nonuniform arrival times. Reproduce from the root with

```sh
python3 -B scripts/layout_launch.py reports/statistics/2026-12-28-layout-lookahead/replay
```
