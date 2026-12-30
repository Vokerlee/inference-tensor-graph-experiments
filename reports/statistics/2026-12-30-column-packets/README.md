# Static column packets on the same TinyViT weights

[Previous independent fields](../2026-12-30-tinyvit-return/README.md) ·
[Prediction before the check](https://github.com/Vokerlee/inference-tensor-graph-experiments/pull/5434) ·
[Compiler](../../../scripts/column_packets.py) · [Capture and plans](column-packets.json) ·
[CPU run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52702694208)

## What changes the decision?

Allow two columns in the same bank to encode their bounded sums together.
With one common output permutation for both banks, **all 36 panels fit in
one issue per token on the full A8 box**. The activation guard loses its
issue-count advantage at this boundary. It can still avoid permutation
and arithmetic. The full adder also ties this count.

This is a stronger control on the same six trained matrices, with no new
inference run. Keep the original order of the 256 input channels. Each
panel has 128 output columns. Two banks see 128 signed activation codes
each and return 16 bits per column each. Recover the exact W4/A8 dot
before applying scales and bias. The result says nothing about accuracy
lost to that quantization.

## Frozen comparison

Predict that four high bits per field suffice after matching, while
one bit and fixed adjacent pairs do not. Test also the entire field
and the best contiguous segmentation. End the comparison at these
interfaces. Failure refers only to the envelope codec.

For one column and bank let L be the sum of absolute weights divided
by their greatest common divisor (one for a zero vector). All recorded
divisors were one. Bias the partial sum by 127L, obtaining an integer
in [0, 254L]. Pass the low 16 − r bits of this biased value separately.
The upper digit has H = ceil((254L + 1) / 2^(16 − r)) possible envelope
values. A group of g columns fits if the product of their H values is
at most 2^(rg) on each bank. Encode the digits as one mixed-radix
integer and reverse by quotient and remainder. This counts the whole
Cartesian envelope, including combinations the common input may never
produce.

A column fails alone when L > 258 on either bank. There are 576 such
columns in native placement. The previous lower bound of 264 allowed
different input permutations for each column. A pair is legal only if
it fits on **both** banks. Assign each legal edge the number of failing
endpoints, omit zero-weight edges and maximize the sum over a matching.
This minimizes uncovered failing columns. Independent columns need no
codec. For fixed order, a prefix recurrence minimizes the largest group
length over all feasible contiguous segmentations.

| High bits r per field | Failed fixed pairs of 2,304 | Uncovered columns after matching of 4,608 | Of these, no possible mate | Panels with uncovered columns of 36 | Pairs used in saved matching, total / peak per panel |
|---:|---:|---:|---:|---:|---:|
| 1 | 525 | 456 | 229 | 30 | 120 / 11 |
| 4 | 172 | 0 | 0 | 0 | 520 / 32 |
| 16 | 120 | 0 | 0 | 0 | 443 / 28 |

For contiguous groups without a permutation, all panels fit. The largest
required group over the panels is six columns at r = 4 and four at r = 16.
The matching minimizes failures, not decoder count. These are sufficient
constructions for the signed input box, not minima across arbitrary codes.

## Cost boundary

At r = 4 the saved permutation needs at most 32 pairs in one panel.
Put them first, then the bypass lanes. One explicit descriptor fits
320 bytes per 16,384 bytes of W4 weights. Reserve 64 enable bits,
128 seven-bit destinations and, for each of 32 pairs on both banks,
two ten-bit masses, one order bit and four bits for the smaller radix
minus one. That radix cannot exceed 16 by the pair test. These are
configuration bytes reused across tokens. They exclude scale and bias
data shared by all controls. A permutation of QKV coordinates must
be undone before head-specific use. At peak service each bank needs
32 high-digit encodes and decodes per panel, in addition to bias
handling and routing. A serialized implementation can lose the tie.
No hardware time, silicon area or energy saving is inferred.

## Reproduce

From the repository root with CPython 3.12.16 use the
[workflow](../../../.github/workflows/column-packets.yml) or replay
the saved 4,608 pairs of integer masses offline after installation.

```sh
python -m pip install numpy==2.5.4 networkx==3.7
python -B scripts/column_packets.py --replay reports/statistics/2026-12-30-column-packets/column-packets.json
```

Omit the replay argument to fetch the header and the six F32 QKV ranges
of the [pinned checkpoint](../../../models/tinyvit-11m/README.md).
The script requantizes the weights and checks each digest against the
previous capture before writing `column-packets.json`. Replay verifies
the plan using the saved masses without fetching weights. Both routes
check the earlier failure counts, observed maxima, disjointness and
round trips of boundary and middle values. The general round trip
follows from Euclidean division. Reopen for actual routing cost or a
different receiver constraint.
