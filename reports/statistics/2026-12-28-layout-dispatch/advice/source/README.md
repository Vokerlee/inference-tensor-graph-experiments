# Packet delivery when a controller reveals requests sequentially

[Five freely placed byte transfers](calendar.md) · Exact sender lookahead and a control with no gain.

[Updated 37-bit codes](clustered/README.md) meet the three-request
lower bound and retain the minimum initial reads on both profiles.
The comparisons below record earlier constructions.

[Problem and cost tables](../README.md) · [Sender check](../../../../../../scripts/layout_source.py) · [Paired records](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52282569694)

The receiver chooses a kernel for the next block from the packets
delivered so far. The sender reads three-bit precision requests in order.
At block *i*, a sender of lookahead *h* has seen at most the first
min(12, *i* + *h*) requests. Each packet must identify the current
request together with an offline-optimal action, given earlier packets.
Packet sizes are fixed. Both endpoints know the cost table.

**The initial packet length and the sender's lookahead are separate
resource limits.** The previous 37-bit codes require up to nine and
ten future requests in the sender. The first packing heuristic attained a
lookahead of four. One more bit at the end permits three. The first
packet still contains six bits in ResMLP 2 A and seven in 2 B.
The sender has to see at least three future requests in the worst
case, even with unlimited transmission. Composing sender and receiver
would otherwise contradict the [opposite layout witnesses](../../README.md).
A subsequent packing attained three at 37 bits on both tables.

| Two-thread profile | Total bits | Before block one | Original sender lookahead | Reassigned ranks | New ranks | Sender bytes | Receiver bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 37 | 6 | 9 | 5 | 4 | 4,560 | 2,710 |
| B | 37 | 7 | 10 | 6 | 4 | 6,590 | 4,226 |
| A | 38 | 6 | — | — | 3 | 4,186 | 2,002 |
| B | 38 | 7 | — | — | 3 | 5,282 | 2,994 |

After the first packet send three bits per block, clipping the last
packet to the total and sending zero thereafter. The resource counts
are serialized table sizes, without runtime variables or code. Both
payloads take five bytes if padded. The six and seven bit thresholds
are specific to the indicated 37-bit designs. At 38 bits we deliberately
keep the same initial read for comparison. All schedules and histograms
are in [sender.json](sender.json), [regrouped.json](regrouped.json)
and [bounded.json](bounded.json). [source.json](source.json) records
the image digests, link counts and equality checks.

## Exact condition and construction

Fix the number of future requests h. At each request prefix of length i,
partition continuations of length min(h, 12−i) into cells. A cell
represents a single packet prefix and one layout. Every child cell
must project into a single parent cell after prepending the child's
request and truncating to h letters. Each transition must extend
a shortest prefix path. A parent cell can support at most as many
child cells across all next requests as there are packet symbols.
The root uses one empty prefix and the initial layout. Each leaf
must use an optimal final layout. Necessity follows by grouping actual
packet histories. Conversely, assign distinct symbols to each parent's
child cells. The sender identifies its cell from the requests it has
seen and the receiver follows the resulting edge.

[Partition enumeration](../../../../../../scripts/layout_sender_cells.py)
and [decoding trees](../../../../../../scripts/layout_sender_cells_test.py)
agree on 1,944 tests, including ties and missing exits. A four-block
example checks all 4,096 words. There the kernel choices need one
future letter while a 5,3,3,3-bit stream needs two at the sender.

For twelve blocks we build a sufficient assignment backwards.
A rank identifies a path to the current node. Join ranks when some
continuation of the specified length is common to both, then take
connected components. At each child all ranks in a component for
h−1 letters must project to one parent rank. A packet extension
selects a child rank. Pack each component into an eligible parent
rank using only shortest-path predecessors. The first implementation
preserves the layout counts. The second may allocate additional ranks.
A failed packing is inconclusive.

A separate forward calculation labels ranks by their packet prefix
through a fixed cut. After each observed request, a rank inherits
its parent's label. Once all labels agree the sender can emit that
prefix. Every rank extends to a complete word, so any disagreement
certifies that the prefix cannot yet be emitted by that code.
The check groups identical label partitions and counts all 2^36 words
on each profile.

The packed sender uses a queue of h+1 offsets. After accepting the
next request, it follows any surviving rank backwards through these
links. All such paths agree on the oldest packet due. Every link in
the packed image is checked. For both designs the emitted kernels
reproduce all 128 archived two-thread routes. These are route replays,
not additional model executions.

## Endpoint cost

Single CPU thread on a [Xeon Platinum 8573C](environment.txt), 4,096
uniform plans per profile, five warm-up and 31 shuffled measured rounds.
All four methods materialize twelve outputs. The sender writes packet
values, the other three write kernel IDs. Each output is checked against
the Python implementation or offline planning outside the timed interval.

| Median ns per plan | [2 A](axis-2-0.csv) | [2 B](axis-2-1.csv) |
|---|---:|---:|
| Direct compact dispatch with three future requests | 29.01 | 32.34 |
| Sender only | 55.92 | 55.91 |
| Receiver only | 13.21 | 13.21 |
| Sender followed by receiver | 74.45 | 74.27 |

These measurements use the 38-bit code and the same stored prices as
the sender tests. They exclude transport, waiting, table construction
and inference. The implementation uses one byte per packet value
in memory. The receiver alone was faster in every round. Both ends
on one CPU took longer than direct dispatch in every round. If all
requests are local, direct dispatch is preferable in this comparison.

## Reproduction

The layout verification archive includes the data for checks 22–27.
Use Python 3.12 without external packages. The native timing additionally
uses GCC 13 on Linux. For a fresh measurement in a new directory, run
the following commands at the repository root.

```sh
d=reports/statistics/2026-12-28-layout-dispatch/advice/source
python3 -B scripts/layout_sender_cells_test.py
python3 -B scripts/layout_sender.py "$d/sender.json"
python3 -B scripts/layout_regrouped.py "$d/regrouped.json"
python3 -B scripts/layout_bounded.py "$d/bounded.json"
python3 -B scripts/layout_source.py "$d/bounded.json" "$d/source.json"
python3 -B scripts/layout_source_records.py "$d"
out=$(mktemp -d)
python3 -B scripts/layout_source_input.py "$d/bounded.json" "$out"
g++-13 -O3 -march=native -std=c++20 -Wall -Wextra -Werror scripts/layout_source_time.cpp -o "$out/timing"
for file in "$out"/*.in; do
    prefix="${file%.in}"
    "$out/timing" "$prefix.src" "$prefix.dst" < "$file" > "$prefix.csv"
done
```

[Fixed sender](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52279912995) · [Reassignment](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52280353926) · [New ranks](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52281503750) · [Cell tests](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52281746477) · [Sender image](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52282055714) · [Timings](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52282356929)
