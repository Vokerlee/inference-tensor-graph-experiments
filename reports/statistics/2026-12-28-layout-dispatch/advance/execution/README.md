# Partial flags in a running network

[Parent question](../README.md) · [Replay](../../../../../scripts/layout_release_replay.py) · [Pinned inputs](../../../../../.github/workflows/layout-release-replay.yml) · [Recorded run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52230746959)

For each of the eight [original profiles](../../../2026-12-28-layout-lookahead/replay)
a reader supplies individual precision flags on the [minimum schedule](../advance.json).
An iterator dispatches each kernel during inference. A second execution
gets a route computed with the full word before inference. Both use the
same measured prices, model and image. The time of either execution
is outside this comparison.

| Model | Profile entries | Word cases | Paired outputs | Different routes | Different outputs |
|---|---:|---:|---:|---:|---:|
| ResMLP-12 | 4 | 26 | 260 | 0 | 0 |
| MobileNet | 4 | 20 | 200 | 0 | 0 |

Each profile uses its five recorded cases. Where early flags are
necessary, add both words of the first conflict (three ResMLP
profiles). Counts include repeated words across cases. Each route
executes on ten images. These are paired checks of dispatch,
not independent accuracy trials. We have no evidence here of a
speedup or of equivalence to a network with different precision.

The [one-thread B record](axis-1-1.json) shows what the early request
does. With prefixes 0001, changing the next token-mixing flag switches
the fourth implementation between 18 and 22. In each case the
streaming implementation agrees with the full-word planner.

Each record contains the original price file SHA-256, mask words,
implementation indices for both paths, the additive minimum price in
nanoseconds, ten maximum absolute differences and a SHA-256 digest of
the paired contiguous output tensors in execution order. Digests
identify this run, not a cross-platform equality requirement.
[Environment](environment.txt) · [Host](cpu.txt).

[Tie search](ties.json) covers all 32 individual profiles, including
the later captures. A null result means no word has two minimum
paths with different boundary layouts after retaining one cheapest
implementation per transition. Ties among discarded implementations
are outside this test. Only the eight original profiles were executed
here. To reproduce, run the linked workflow with Python 3.12.16 or
follow its setup and run `python3 -B scripts/layout_release_replay.py`.
