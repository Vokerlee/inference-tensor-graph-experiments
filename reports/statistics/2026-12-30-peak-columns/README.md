# A late activation peak at a trained convolution byte

**Decision.** A one-pass implementation of this operator cannot budget
one retained byte per original input. The bound is 9,896 bits versus
9,216 available. An advance peak permits a 2,192-bit implementation.
The latter requires the peak from outside the pass. It is not free.

## Scope and prediction

Use the [frozen operator and all tests](../../../data/peak-columns-20261230/README.md).
The [earlier banks](../2026-12-27-dense-operands/README.md) are
four-bit rowwise encodings of five 128-channel 3 by 3 convolutions
in each decoder. The arithmetic around those weights is specified
for this study. The input is any finite binary16 patch. Deliver an
exact signed byte per output channel at completion. The patch peak
sets a common symmetric four-bit scale before the product. A fixed
signed byte bias, division by 128, ties to even and signed clipping
follow it. Count all data-dependent state with no side information,
external writes or repeat reads.

Every static order of the nine complete spatial vectors has one
of 36 possible unordered final pairs. All ten banks pass all 36
checks. Each entry below gives the minimum and maximum number of
rows eligible for the proof, over the 36 pairs. Every pair retains
896 nonzero and distinct earlier columns up to sign on its eligible
rows. In particular fewer than 128 rows can suffice.

| Layer in decoder up block 3 | SDXL rows | SD 1.5 rows |
|---|---:|---:|
| residual 0, convolution 2 | 112–127 | 123–128 |
| residual 1, convolution 1 | 120–127 | 125–128 |
| residual 1, convolution 2 | 109–123 | 119–125 |
| residual 2, convolution 1 | 117–128 | 127–128 |
| residual 2, convolution 2 | 103–115 | 126–128 |

## What the row checks certify

Let S be the sum of absolute weights in the last two sites. A unit
weight there can set the peak with either sign, contributing ±7.
A second unit and the remaining coefficients supply every integer
in the interval from −7(S−1) to 7(S−1). Indeed a unit supplies
−7 through 7 and each further weight has magnitude at most seven,
so translated intervals overlap. Including the first unit therefore
supplies every shift from −7S to 7S. The last nonpositive rounded
sum occurs at 64 minus the bias. Its magnitude is at most 192.
Taking u = S − 28 therefore suffices for moving any earlier sum
of magnitude at most 7u to that boundary.

Let v denote the sum of squared earlier row weights. The test
u² ≥ 13v bounds the chance that randomly signed partial sums,
in decreasing order of assigned magnitudes, leave [−u,u] by
2 exp(−13/2) per row. Apply the exponential bound to the first
crossing of either side, with the cumulative squared weights as
variance bound. The sum over 128 rows is below one half. Summing
by parts bounds each quantized prefix by 7u for every peak.

Assign distinct magnitudes out of 1,536 to the 896 prefix positions.
For each assignment at least half the sign patterns therefore permit
a shift on every eligible row. The largest magnitude with a different
signed column can be made to round to one while every smaller
magnitude rounds to zero. Shift the smaller sum on a distinguishing
row to the boundary. The final bytes differ. Hence the number of
required states is at least 2^895 times the product of integers
641 through 1,536. The ceiling of its binary logarithm is 9,896.
This counts inputs by a mathematical construction. It does not
assume a distribution for the trained activations.

Given the peak in advance, each row needs one signed 17-bit sum
since 1,152 × 7 × 7 = 56,448. Add a 16-bit peak. The comparison
is between state sizes at acquisition boundaries with unrestricted
transitions. Another pass, interleaved channel tiles, adaptive site
orders, intermediate rounding or a change to the required bytes
needs a separate argument. Do not multiply this per-patch bound
by the number of overlapping windows. No model quality or latency
result is implied.

## Reproduction

Run `python3 -B scripts/peak_columns.py` from the repository root
at [91b205b275ac](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/91b205b275ac4354e22b029e1c986a37d8715086)
using Python 3.12.16 and NumPy 2.5.4 with assertions enabled.
Only the frozen tensor ranges and headers are requested. Both
original and four-bit digests are checked.
[Hosted job](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52812527079) ·
[Result](peak-columns.json), SHA-256
`656e7afc7eede437d197b128fc65d42e348010a33f48688ce6ab043b239ada8a`.
The retained row counts follow the lexicographic order of final
pairs among row-major spatial indices 0 through 8.
