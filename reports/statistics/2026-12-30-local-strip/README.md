# Ten whole returns for one convolution strip

[Prediction](../../../data/local-strip-20261230/README.md) ·
[Executable certificate](../../../scripts/verify_local_strip.py) ·
[Integer bounds by issue](local-strip.json)

## Decision

The local comparator for the [paired strip schedule](../2026-12-30-strip-service/README.md)
can use ten issues instead of the twelve obtained by processing each
point of one common grid separately. A row is one horizontal tap row
over 128 input channels. Each issue returns the sum of two 128-product
panels in a single spatial direction. Every slot uses signed bytes.

Use the endpoints 0 and infinity for all three rows. The other points
are 1, −1, −2 and 1/2 for the first row, 1, −1, 2 and −1/2 for the
second, and 2, −2, 1/2 and −1/2 for the third. Six interior directions
then have two rows each. Each endpoint needs two issues. On the third
row its unscaled coefficients are 4, −17, 4 at alternate sites.
Use 4 times the form with coefficients 1, −4, 1 and subtract the
middle site. The two products share a destination and use both panels
of a single issue. All ten scales and both operands are explicit in
the checker.

## Exact check

Compare with four consecutive valid 3 by 3 cross-correlations of a
3 by 6 input. For each of 18 scalar positions and 9 taps, compare
the four coefficients of the output numerator with the direct
coefficient times 120. There is no tolerance. The circuit never
mixes input channels before the dot product. The same coefficient
identity thus holds for the sum over all channels.

| Check | Result |
|---|---:|
| Mismatches among 648 input, tap and output coefficients | 0 |
| Mismatches after deleting the middle-site correction | 1 |
| Magnitude of an unsplit endpoint feature at activation peak 6 | 150 |
| Largest operand bounds at peak 8, activation and weight | 120 and 112 |
| Largest numerator bound, 128 input channels | 79,822,848 |

The bounds sum absolute values, including all partial sums before
exact division. The domain covers signed four-bit operands, including
−8, and permits +8 as an additional test. Compare the earlier paired
program on the common activation peak of six and weight peak of seven.
The identity check establishes feasibility. Optimality requires a
separate lower bound. No claim follows about end-to-end speed, image
quality or the prevalence of such strips in deployed networks.

## Reproduction

From the repository root at
[`4052d87248c4`](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/4052d87248c403f3876c301160d028ef2f7597ad)
run `python3 -B scripts/verify_local_strip.py` with CPython 3.12.16.
There are no third-party dependencies. The [hosted check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52783663667)
writes `local-strip.json` with SHA-256
`953bf0a8712af073adb9ece5e69c3542ab6c0a2fc657777b50633d6a7e3bf9b1`.
Repeat if operand range, tap support, issue width or decoder arithmetic
changes.
