# Can one short message replace waiting for future masks?

[Dispatcher results](../README.md) · [Request alphabet and prices](../../2026-12-28-layout-lookahead/README.md) · [Initial-message witnesses](advice.json) · [Window witnesses](windows.json) · [Decoder sizes](packed.json)

## Answer

An encoder sees the entire precision sequence and sends a single index
before block one. The decoder still receives each precision request.
With delay h, it must choose the kernel at block i by the time request
min(n, i+h) arrives. It must match minimum **profiled additive cost** on
every legal word. All coefficients are from one known price profile.
The encoder and decoder share this table and the dispatch convention.

| Profile | Messages at h = 0 | h = 1 | h = 2 | h = 3 | Initial bits at h = 0 | Decoder bytes at h = 0 |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2, all four | 1 | 1 | 1 | 1 | 0 | 204 |
| ResMLP 1 A | 1 | 1 | 1 | 1 | 0 | 252 |
| ResMLP 1 B | 2 | 1 | 1 | 1 | 1 | 348 |
| ResMLP 2 A | 64 | 8 | 2 | 1 | 6 | 7,308 |
| ResMLP 2 B | 64 | 4 | 2 | 1 | 6 | 8,348 |

Once a single message suffices it also suffices at all larger delays.
For a two-thread ResMLP run, six bits can name a causal dispatcher that
never reads ahead. A one-request window reduces this to three or two
bits. The fixed-length cost is the ceiling of the base-two logarithm
of the alphabet size. The byte counts include headers, offsets and
all transitions. The producer's encoder and physical kernels are excluded.

The message is extra information, not a compressed representation of
the 36 precision bits. It replaces the need to have some of those bits
available *early*. A controller that only discovers the future by
running the network cannot in general produce the message at launch.
An upstream planner that sees the entire word could instead send one
exit bit per block, or the whole kernel plan. Selecting the right code
costs a forward and a backward pass over precompiled transitions.
No speedup over planning the whole route is assumed.

## Why the number is exact

Use nodes of the observation tree after each decision. Children branch
on the newly visible requests. At a node retain only shortest paths to
each layout, including ties. Any longer prefix to the same layout can
never recover. Think of one candidate path per candidate message.
For each subtree three integer lower bounds suffice to describe the
required population. Write these as L, R and K for paths ending in
layout 0, paths ending in layout 1 and total paths. A larger population
can discard excess paths. At a leaf K = 1, with L or R equal to one
only when that exit alone is optimal including the terminal conversion.

For each child and each nonempty subset of its exits consider the
parents that can feed those exits along shortest edges. Demand for
the three subsets is the child's L, R or K. A demand supported by only
one parent layout raises its corresponding bound. Take all maxima
over the children. The parent total is the larger of L + R and the
largest child total. An unreachable exit has zero demand.

These inequalities are sufficient. Once a child is known, choose exactly
its required total and assign at least the two separate minima. The
first exit receives the larger of its minimum and the total minus all
capacity able to reach exit one. Give the rest to exit one. Serve exits
with a single possible parent first, then divide the flexible capacity.
A message cannot split between exits at the same observation. The same
messages can be reused at different children, whose observations differ.

There is also a lower certificate independent of the allocation. Join
two words when some cut forces opposite optimal layouts while the
observations through that cut coincide. At each subtree, a forced
population of size L or R has a clique of that size forcing the
corresponding layout. A bound inherited through a singleton parent set
passes the child's clique up. For a total inherited from a child reuse
its clique. For a total L + R take the union of the forced cliques.
Cross pairs conflict at this cut. This proves that a largest clique
and the minimum number of messages coincide, including for any restriction
to a nonempty subset of words. The graph of conflicts is therefore
perfect. Pairwise certificates rely on the two-layout assumption.

## Physical execution

[Recorded outputs](execution) · [Inference driver](../../../../scripts/layout_message_replay.py) · [Inputs and setup](../../../../.github/workflows/layout-message-replay.yml) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52249248252)

Take one witness per zero-preview message on each profile. Encode the
full word once and let the decoder consume one request at a time during
the forward pass. Check that the preceding kernel has been emitted
before the next request can be read. Compare to a precomputed offline
route on each of ten held-out images. Across 135 profile-message cases
all kernel choices matched and all 1,350 pairs of finite output tensors
were elementwise equal. The physical replay covers those words only.
It tests functional agreement, not predictive accuracy or inference speed.
The offline check reconstructs the routes and checks reported differences.
It cannot regenerate tensors from hashes alone.

## Verification

[Encoder](../../../../scripts/layout_advice.py) · [Independent pricing](../../../../scripts/layout_advice_test.py) · [Windowed solver](../../../../scripts/layout_message_windows.py) · [Byte decoder](../../../../scripts/layout_message_table.py) · [Workflow](../../../../.github/workflows/layout-advice.yml) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52249083542)

The lower check prices each witness from both ends of the chain and
verifies every conflicting pair. The upper check groups equal normalized
prefix costs and populations. For each profile at zero delay a second
check follows the serialized transitions of every surviving message,
counts all words and verifies exactly one optimum survives per word.
This is a property of the constructed code. It does not imply uniqueness
of the optimum itself. The small-chain check exercises 480 cases with
10,080 words including ties. With two layouts the summary at each
prefix is constant in size in integers. The number of distinct normalized
prefixes can still grow exponentially.

From the repository root with Python 3.12 and assertions enabled, run

```sh
d=reports/statistics/2026-12-28-layout-dispatch/advice
python3 -B -S scripts/layout_advice_test.py "$d/advice.json"
python3 -B -S scripts/layout_message_windows.py "$d/windows.json"
python3 -B -S scripts/layout_message_table.py "$d/packed.json"
python3 -B -S scripts/layout_message_records.py "$d/execution"
```

These are checks 10 through 13 of the [offline archive](../../../../docs/verification-archives.md).
The [advice model](https://doi.org/10.1145/2993749.2993766) counts initial
information and [automata exploration](https://doi.org/10.4230/LIPIcs.CSL.2023.24)
studies concurrent path choices. Only the selected route needs to execute here.

## What does one fewer bit cost?

[Exact prices by alphabet](loss.json) · [Threshold test](../../../../../scripts/layout_message_game.py) · [Exhaustive control](../../../../../scripts/layout_message_sets.py) · [Search run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52255272522)

The request arrives just before its own block. The encoder has the entire
word. Among sets of at most 2^b deterministic policies, minimize the largest
excess over the offline optimum for the same word. The encoder picks the
cheapest member for that word. These are **profiled, additive nanoseconds**
for fixed prices. They do not measure changes in end-to-end inference time.

| ResMLP profile | 0 bits | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 A | 183,677 | 106,109 | 73,275 | 49,249 | 34,276 | 20,871 | 0 |
| 2 B | 170,780 | 105,602 | 69,133 | 52,634 | 33,233 | 19,805 | 0 |

ResMLP 1 B drops from 3,689 to zero at one bit. ResMLP 1 A and
all MobileNetV2 profiles already attain zero with no message.
The largest improvement in the two displayed rows is the first bit.
The exact six-bit requirement does not by itself price the last bit.

### Why the test is exact

Each message starts with one path. For a transition from p to f with
price c, charge the minimum prefix cost at p plus c minus the new minimum
prefix cost at f. At the end add the minimum prefix cost at the final
layout plus conversion minus the overall optimum. All charges are
nonnegative and telescope to the path excess. Normalizing the minimum
prefix vector after each block requires subtracting the removed increment
from that block's charges.

At budget B discard paths with accumulated charge above B. After every
possible next request, route each remaining message exactly once. A choice
must survive all further requests. At a leaf some path must still meet B
after the terminal charge. The order of these quantifiers permits choosing
a message with knowledge of the word. No individual dispatcher is allowed
to inspect a future request. Equal layouts and accumulated charges permit
permutations at that observed prefix. Splitting such a group by counts
therefore enumerates all necessary choices.

The zero-charge demand test gives a sufficient stopping rule. Conversely,
if permitting **each** charge up to B separately still requires more
paths, the total budget cannot suffice. Both tests retain the reachable
prefix states. For identical successor prefix vectors one request can
subsume another when it permits a subset of transitions and none is
cheaper. In 2 A at five bits the separate-charge relaxation gives only
14,973 ns. A total budget of 20,870 ns still fails.

### Where pairwise conflicts stop working

Take three blocks. A fixed first request lets the first exit predict the
second bit. Each of the next two blocks pays one for a wrong prediction
of its request by the previous exit. The second exit predicts the last bit.
All exits are free to choose. The offline cost is zero. At budget one any
pair of the four words can share a policy. If the second bits differ, the
second request distinguishes the words in time to predict the third bit.
If they agree, predict that common bit first. Yet a single policy can be
forced to miss both predictions. Two messages suffice by revealing the
second bit. Thus a pairwise conflict graph alone cannot certify this budget.

### Recheck

From the experiment root run

```sh
python3 -B -S scripts/layout_loss_check.py reports/statistics/2026-12-28-layout-dispatch/advice/loss.json
```

This tests feasibility at every reported integer and rejects one nanosecond
less for each positive value. It also compares 720 tiny cases with explicit
policy coverage. The separate discovery script searches within a time
budget and may return an interval. The verification above has no timeout
and never treats an incomplete search as a proof. Complexity can grow
exponentially with the message count. The 1,350 physical replays elsewhere
in this report apply only to the zero-loss decoder.
