# A sender and receiver meeting both lower bounds

[Earlier encoders](../README.md) · [Request coding](../../README.md) · [Hosted verification](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52289357459)

Take the two ResMLP profiles with two inference threads. There are
12 three-bit requests and every one of the 2^36 words is legal.
After the initial packet, transmit three bits per block, clipping
the last packet to the budget. The decoder recovers the current
request and issues an optimal kernel on each step.

| Profile | Initial bits at 36 total | Initial bits at 37 total | Future requests at sender | Raw flags plus one hint, lower bound | Sender / receiver bytes |
|---|---:|---:|---:|---:|---:|
| A | 12 | **6** | **3** | 9 | 5,176 / 3,082 |
| B | 11 | **7** | **3** | 8 | 7,476 / 4,770 |

The first two columns are minima even if the encoder sees the entire
word. The 37-bit codes also attain the minimum source preview. Composing
the sender and receiver would otherwise permit a direct dispatcher
with two future requests. For A, 000002000000 and 000002000200 force
opposite exits after block seven. For B, 000000000000 and 000400000000
force opposite exits after block one. In each pair the first differing
request is three blocks beyond the decision.

## Construction and checks

Keep the [partition criterion](../README.md). When a packet history
at a child prefix can occur after several short continuations, packing
it with others can force additional histories to share their parent
two levels earlier. We vary the order of the indivisible groups and
choose among 20 packings at each prefix type. For a packing with N
histories let d range over the sizes of components joined by observations
of two further requests. Minimize 10N + λ sum d(d−1), breaking ties
by the largest component after two and one observations, then N.
Try seed 0 and λ = 0, then seed 1 and λ = 1. This is a construction
heuristic. Necessity follows separately from the price tables.

[Check 28](../../../../../../../scripts/layout_clusters.py) compares
all shortest transitions with the compiled table, counts the surviving
words and checks the [sender deadlines](clusters.json).
[Check 29](../../../../../../../scripts/layout_source.py) verifies
all 3,842 and 7,107 serialized back links and the [image hashes](source.json).
The reconstructed code matches the archived 64 physical routes per
profile. This reuses recorded routes without executing the network again.

## A stronger control at the same payload

Give the sender the entire plan and one arbitrary bit in addition to
all 36 raw flags. Each flag has a fixed position and must arrive by its
own block. The hint position is fixed too. For cuts i < j choose a
future flag a at i and a later flag b at j. In each certified triple,
a base word and its b-flip require the same exit at i, while flipping
a alone gives the opposite exit. The b-flip changes the exit at j.

If a has not arrived by i, the hint must arrive by i. If b has not
arrived by j, then it was absent at i as well. The a-flip must
therefore receive a different hint from either other word at i.
Those two words must also receive distinct hints at j. One bit
cannot distinguish three values.

| Profile | Cuts | Early flag indices | Later flag indices | Verified triples |
|---|---|---|---|---:|
| A | 2, 6 | 6–11 | 18–26 | 54 |
| B | 1, 10 | 3–9 and 11 | 30–33 | 32 |

Flag indices start at zero, low bit first. For A an initial eight
bits allow at most five raw future flags at cut two. At least one of
the six must be absent. Since the hint is now due, only four extra
raw flags fit by cut six, fewer than nine. For B, seven initial bits
leave four and then three positions, fewer than eight and four.
[Check 30](../../../../../../../scripts/layout_hint_cut.py) reprices
all [triples](triangles.json) independently. These bounds do not assert
that nine and eight suffice for systematic codes.

## Cost of encoding and decoding

[One Xeon 6975P-C thread](environment.txt), 4,096 words per method
and 31 shuffled rounds. Median nanoseconds per plan from the
[A](axis-2-0.csv) and [B](axis-2-1.csv) records follow.

| Profile | Direct | Sender | Receiver | Both endpoints |
|---|---:|---:|---:|---:|
| A | 24.4 | 42.7 | 9.9 | 53.3 |
| B | 25.0 | 42.8 | 9.9 | 53.0 |

The isolated receiver took less time than direct dispatch in all 31
rounds per table. Both endpoints together took longer in every round.
The native code passes one byte per packet symbol, excluding physical
bit transport, waiting and kernel execution. The advantage concerns
what is possible with a limited initial read. Both 36 and 37 bits take
five bytes when padded independently. No speedup of inference follows.

## Reproduction

[Code and timing run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52288608412) · [Triple generation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52289120039) · [Native workflow](../../../../../../../.github/workflows/layout-clusters.yml)

From the repository root with Python 3.12 and assertions enabled, run

```sh
d=reports/statistics/2026-12-28-layout-dispatch/advice/source/clustered
python3 -B -S scripts/layout_clusters.py "$d/clusters.json"
python3 -B -S scripts/layout_source.py "$d/clusters.json" "$d/source.json"
python3 -B -S scripts/layout_hint_cut.py "$d/triangles.json"
python3 -B -S scripts/layout_cluster_check.py "$d"
```

[Check 31](../../../../../../../scripts/layout_cluster_check.py) checks
both direct conflicts, recomputes the unrestricted minimum initial
lengths, verifies the systematic lower bounds and reads the native
timings. Use the linked workflow to repeat the native measurement.
