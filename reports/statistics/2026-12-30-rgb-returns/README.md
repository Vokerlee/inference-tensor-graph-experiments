# Do three ordinary byte sums suffice for the trained RGB projection?

**The frozen exclusion failed.** The trained rows admit the required
four modular triples. The certified answer count reaches only 56.5% of
the capacity upper bound for three independently recoded sums. The
test does not decide whether three such sums suffice. Six ordinary
sums are sufficient. An explicitly bounded change to the requested
values permits three.

[Prediction before execution](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/e93aabb91ac7d1d50b7d4966deef8b2165dc9e3f/data/rgb-returns-20261230/README.md) ·
[Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52741110186) ·
[All counts and witnesses](rgb-returns.json)

## Scope and separation from the earlier test

Keep the final convolution of the [trained SDXL decoder](../2026-12-25-trained-rgb/README.md).
The earlier study investigated inputs before normalization and reproduced
several BF16 operations. Here the boundary moves directly to one
interior convolution window. Quantize the three FP32 weight rows to
symmetric four-bit integers independently, using maximum magnitude
divided by seven and nearest-even rounding. No other layer is executed.
The test grants the input the full signed integer domain. No statement
about samples from a trained network follows.

The stored order is input channel, kernel height, kernel width. Its
1152 columns form twelve consecutive groups of 96, paired in order.
Take integer peak P in each group and digit k in 0 through 11.
The activation reconstruction is P(2k−11)/12. The last coordinate
anchors the peak. All twelve digits occur on the other coordinates.
The exact answer is the vector of three weighted sums, before applying
the row weight units, bias, any rounding or a display conversion.

## The frozen comparison

| Quantity | Observed value |
|---|---:|
| Selected zero-based group numbers | 0, 2, 4, 6 |
| Determinants of the first qualifying triples | 1, −1, −1, 11 |
| Corresponding group peaks | 20735, 20724, 20592, 19008 |
| Peak on the eight other groups | 20736 |
| Free columns on those eight groups | 760 |
| Nonzero columns and distinct unoriented directions | 370 and 84 |
| Independent pairs and triples of column indices | 63,360 and 5,992,377 |
| Weighted count including the empty set | 7,983,524,418 |
| Lower bound on distinct joint answers | 71,181,905,641,992,521,515,008 |
| Capacity upper bound for three sums | 126,015,545,373,369,505,873,921 |

The four determinants are units modulo 12. In the scaled digit sum
each selected group coefficient equals 12⁴ minus a different power of
12. Reading the four low positions in succession recovers the selected
digits. Thus the remaining answer count is multiplied by 20736³.
For each size j, count independent sets of columns with weight 11^j
as in the [derivation](https://github.com/Vokerlee/edge-ai-inference-codesign-phd/blob/196549c3af8e6289dc48e9e4a09d554d299f8b2d/notes/core/joint-returns-for-independently-scaled-matrix-inputs.tex).
The calculation counts triples once by subtracting coplanar sets
of distinct directions and again by projecting along each pivot.
The latter sum, 17,977,131, equals three times the independent count.

A signed byte product spans at most 32640 integer steps. Three
independent results with 4608 total products therefore convey at most
(1 + 32640 × 1536)³ outcomes, even if the lengths are redistributed.
This is an upper bound. In particular it ignores the restriction that
a physical array may broadcast one common vector to all columns.
The gap cannot be interpreted as a winning implementation.

## Ordinary implementations

For each peak write P = a(144h + l). Feed the signed byte ak−64.
Use weights hw and lw for each original four-bit weight w. These
multipliers are fixed by the public peak.

| P | a | h | l |
|---:|---:|---:|---:|
| 20736 | 12 | 12 | 0 |
| 20735 | 13 | 11 | 11 |
| 20724 | 12 | 12 | −1 |
| 20592 | 13 | 11 | 0 |
| 19008 | 12 | 11 | 0 |

For one row let H and L be the high and low dot results. The exact
numerator is 2(144H + L) plus the sum of w(144h + l)(128−11a)
over the row. Divide by 12. The six returned integers share one
1152-byte activation vector. The script checks signed byte ranges
and 6480 term identities including both controls. Bounds on each raw
dot and on the final numerator fit signed 32 bits. Wider intermediate
arithmetic is allowed for recombination.

Alternatively round each peak to the closest multiple of 144. The
low dot disappears. Only the first two special peaks change, by 1
and 12. The deviation is bounded by 11/12 times the sum over columns
of the absolute weight times the absolute peak change.

| Row in stored order | Absolute bound in unscaled row units | Fraction of the row envelope |
|---|---:|---:|
| 0 | 5423/4 | 493/4947011 |
| 1 | 5137/3 | 467/4338793 |
| 2 | 4235/3 | 385/4054727 |

The envelope is 11/12 times the sum of absolute weights times original
peaks. These fractions do not bound error relative to a cancelling
output. Requantizing the original source at the maximum over each
pair instead yields the same peak 20736 on all packets and needs
three results for that different quantizer. Neither control recovers
the original answer exactly on every input. The six-result and
three-result plans can both fit a wide output port. The test does
not measure service time, task quality, energy or memory use.

## Reproduction

Use [the recorded Python](environment.txt) and the standard library.
Run `python3 -B scripts/rgb_returns.py` from the repository root.
Compare the generated file with [rgb-returns.json](rgb-returns.json).
The [script](../../../scripts/rgb_returns.py) reads only a pinned
27816-byte header and the 13824-byte FP32 output kernel, checking
both digests. Pass `--weights` with an existing pinned safetensors
file for offline replay. The [workflow](../../../.github/workflows/rgb-returns.yml)
uses the same command. No parameters or generated images are archived.
