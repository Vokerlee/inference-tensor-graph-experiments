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
