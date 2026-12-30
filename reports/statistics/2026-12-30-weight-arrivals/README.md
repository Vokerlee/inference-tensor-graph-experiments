# Loading weights on ticks released by raw window reuse

[Predeclared decision](../../../data/weight-arrivals-20261230/README.md) ·
[Replay](../../../scripts/weight_arrivals.py) · [Results](weight-arrivals.json)

The [conditioned image schedule](../2026-12-30-conditioned-image/README.md)
was compared with a fixed local program. A controller can also wait
for scale labels. Its two choices here are the
[ten-issue individual program](../2026-12-30-local-strip/README.md)
and an eighteen-issue equal-step pair at vertical distance one or two.
The latter can take both differences locally, since the windows share
one or two rows. All counts concern the same 256 by 256 output.

## Changed comparison

The original numerical pattern has row-independent peak magnitudes
at each horizontal strip position. All 8,192 vertical pairs fit. On
that input both approaches take 147,456 matrix issues. Its arithmetic
and queue checks remain useful. The input does not establish an
issue advantage over dispatch.

For the new adverse case take a reconstruction error of at most
max(2, P/7) for raw peak P. Steps four and eight suffice over the
raw box. Markers (22, 4) and (48, 0) force the two steps. The
test assigns raw row markers by taking the smallest desired label
among the windows using that row. It checks all four dyadic steps
on every window. The vertical sequence starts at a single low
label and alternates runs of three. Repeat it in each of 64
columns using a private marker location. Any three binary labels
permit one pair. This sequence permits exactly 85 pairs per column.
Thus this two-program competitor can require at least
64 × (10 × 256 − 2 × 85) = 152,960 issues. The same count is an
upper bound on its worst case by choosing the smallest of four and
eight with P at most seven times the step. The matrix serves at
most one issue per tick.

## Replaying a shared 256-byte source

Store raw words in the existing reserved ring before quantization.
The read order stays fixed. Three rows of 129 words fit in 387
of 512 positions. On first access the source feeds the converter
staging bank and the ring. On a hit the ring feeds the staging bank
and the source can supply a weight. Every raw access needs just one
ring operation. Across 147,456 uses the ring hits 114,174 times.
The useful early counts are 1,488 hits before tick 2,250 and 3,276
before tick 4,553, relative to raw intake. Tick 2,250 begins local
weight service. The parent arithmetic path, all activation
conversion slots and all matrix injection times relative to intake
are unchanged.

| Store and delivery option | Before intake, extra ticks | Total model ticks | Margin to 152,960 |
|---|---:|---:|---:|
| Original cold preload, no raw retention | 2,304 | 154,874 | −1,914 |
| One local bank, retain raw words | 816 | 153,386 | −426 |
| Secondary bank of 213 words | 390 | 152,960 | 0 |
| Secondary bank of 214 words | 388 | 152,958 | 2 |
| Secondary bank of 408 words | 0 | 152,570 | 390 |
| Forward the arriving word on first use | 0 | 152,570 | 390 |
| Address two 128-byte halves independently | 48 | 152,618 | 342 |

Every case retains one conditioning tick and 128 reserved ticks.
For each two-bank case the 2,304 weight words are redistributed
without increasing storage. If d words arrive during the first sweep,
each such write uses a different bank from the read. A smaller bank
of b words participates in at most b reads and b writes, so d cannot
exceed 2b. Use successive available source ticks to populate the word
needed at the next chosen tick, finishing at the last injection of
the sweep. Alternate destination banks. The replay checks every word
of all 64 sweeps and the simultaneous port assignments. A direct
forwarding path instead serves the first use at the write tick.

The last control stores just the pairs of tap rows (1, 2) and (2, 3)
for each point and column. Read the left half of the first word and
the right half of the second to recover (1, 3). The 1,536 stored
words include the duplicate middle row. This control needs different
addresses on the two halves but no simultaneous weight read and fill.
No new weight transform arithmetic is required by these alternatives.

## Accounting and limits

The largest argument allocation is 2,041,856 bytes including 2,048
bytes for control. Recording two bits per weight address for replay
uses 576 bytes within this allowance. The half-address option needs
1,845,248 argument bytes. The result side uses 1,853,952 bytes and
the common allocation is at most 17,498,752 bytes. The input and
weight orders are known in advance. Weights can be placed in order
of transfer before inference. The memory model assumes raw
multicast at a miss, one tick between a bank write and a subsequent
read and the indicated routes. It excludes physical clock, area,
energy and a runtime rearrangement of weights.

This is a symbolic word replay. The parent coefficient, output and
pipeline checks are reused by digest. Value-dependent early exits are
excluded. The archived input and the forced sequence serve different
purposes. A two-tick margin is a boundary check and would not support
a device speedup claim. Reopen for a new ordering, port conflict,
start rule, compiler palette or width.

## Reproduction

From the repository root at
[`6627f9d73225`](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/6627f9d73225413beb51389e270711de9e80a30f)
run `python3 -B scripts/weight_arrivals.py` with CPython 3.12.16 and
assertions enabled. The [hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52787231576)
uses only the standard library. The output `weight-arrivals.json`
has SHA-256 `2ccb7301dcdbc8562d79e65055eba16dcad42ee51b4026b52cee6a0774b6dba1`.
