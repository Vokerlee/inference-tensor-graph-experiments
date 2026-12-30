# One raw image, local activation scales and a delayed skip

Does the [matrix schedule](../2026-12-30-inward-reductions/README.md)
still deliver 16 clipped residual vectors every 26 ticks when adjacent
tiles share raw sites but can choose different scales? The
[prearranged patches](../2026-12-30-staged-service/README.md) had
an aligned central section. An ordinary interleaved image does not.

## Result

A constructed 386 by 514 raster of 128-byte sites supplies 12,288
overlapping 6 by 6 patches. Each produces a 4 by 4 region of the
384 by 512 output. The replay uses site identities. It neither samples
activations nor measures a device. Times include a cold start, all
output vectors and one scale byte per tile.

| Quantity | Observed in the trace | Interpretation |
|---|---:|---|
| Source reads of two adjacent sites | 246,720 | 368,640 without horizontal reuse |
| Pairs forwarded from the preceding patch | 73,152 | Before quantization |
| Pairs entering the quantizer | 319,488 | 26 per tile, including the skip |
| Peak queue after each skip write | 2 pairs | Simultaneous pop and push or bypass |
| Minimum skip lead | 2 ticks | Ready before corresponding inverse result |
| Completion from tick zero | 330,033 ticks | Includes 26 new ticks and the last scale packet |
| Argument / result stores | 1,969,920 / 1,798,528 bytes | Separate 2 MiB budgets |
| Common memory | 51,426,048 bytes | Separate image, output, tags, weights and bias |

## Why the alignment matters

Each source tick can return one aligned pair of adjacent sites.
Columns 1 through 4 touch three pairs per row. Four center rows
therefore cost twelve reads on top of the eighteen main reads.
The independent plan overruns its 26 ticks even with free arithmetic.

Use two alternating single-access halves of a 512 by 256 byte ring.
Read the previous raw page and write the new page. The right pair
of each main row arrives in time to fill the next left pair. For
the skip, retain the last site of each of four rows. A warm tile then
needs twelve main reads and eight skip reads. Fetch the skip 271
periods after its main tile. The two first tiles of each row are
offset by 15 periods modulo 128, so their extra six and four reads
never coincide. The worst load is 26. The result port is independent.

For each tile choose the smallest step g in {1, 2, 4, 8} for which
the peak P is at most (D + 1)g. For every integer peak through 8D
and every possible integer entry at that peak, the checker compares
rounded, saturated codes to a nearest-even reference. The step
times the code differs from the entry by at most P/(D + 1), with
equality possible for every tested D from 11 through 15. Use the same
tile step on its delayed skip. The converter requires 256 byte lanes
per tick with a three-tick read-to-ready delay. Peak selection is
assumed to finish within six ticks of the last main pair.

## Applicability and exclusions

The [archived tap summaries](../2026-12-27-tied-receiver/README.md)
give minimum non-skip unit counts U and absolute masses S for
the tied skip, excluding only the matching center argument.
For each step let c be the smaller of five and nearest-even D/g.
Require U at least 45, c(S − 7) at least 292 and c(S − 7c − 15)
at least 512 (263 for step eight and D at least 13). Seven of ten
banks pass this sufficient test and the byte limit. One fails the
margin test. Two with D = 16 exceed the range of this transform.
These are tests of stored weights on a proposed integer block.

The elapsed count is 1,743 ticks below 27 issues per tile and
3,791 below the rounded-up 163/6 issues per tile. These comparisons
use ordinary returns restricted to the same 52 prepared readings
with pooled or per-column slots respectively. The checker verifies
the margins and arithmetic comparisons. It does not derive these
bounds or exclude a different transform. Literal dense im2col
needs 884,736 issues. None of these comparisons implies end-to-end
model speed, quality, frequency, area or energy.

## Reproduce

From the repository root with Python 3.12.16 and assertions enabled,
no downloaded models or external Python packages are needed.

```sh
python -B scripts/shared_image.py
cmp shared-image.json reports/statistics/2026-12-30-shared-image/shared-image.json
```

[Checker](../../../scripts/shared_image.py) ·
[Hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52762064433) ·
[Inputs, resource counts and exclusions](shared-image.json)
