# Which two-sum return is needed on trained filters?

[Frozen predictions and encoders](../../../data/square-return-20261230/README.md) ·
[Checker](../../../scripts/verify_square_return.py) · [Results](square-return.json)

## Decision

At a symmetric activation peak of six, **all ten banks admit a single
prefix shift of 15 bits**. A fixed 16+16 split fails its range test
on all ten. The general encoder works but its extra arithmetic is
unnecessary on this cohort at six. At fifteen, choosing signed widths
and a pairing does **not** rescue any bank. This rejects the second
part of prediction 3. Five banks admit a fixed odd residue, and all
ten pass a costlier test with a column-dependent interval or residue.

The [dense operands](../2026-12-27-dense-operands/README.md) give
the unchanged weights and signed four-bit quantization. The earlier
[grouped test](../2026-12-30-grouped-banks/README.md) asked whether
the weights reveal the required response. Here we retain the
sixteen integer Winograd products of a two-by-two output square.
Their pairing can change. One 32-bit accumulator per output column
takes an encoded prefix after 128 products and 128 further ordinary
additions. Each of the eight returned words must deliver both dots
or their specified residues independently of other words.

## Largest certified activation peak

Each entry is the maximum integer D from 1 through 31 accepted
for every activation in [−D,D]. Columns refer to the five frozen
rules. Labels indicate residual unit and convolution within decoder
up block 3. The last row is a constructed stress bank.

| Bank | Raw 16+16 | Signed shift | Modulo 65535 | Raw intervals | Adaptive prefix |
|---|---:|---:|---:|---:|---:|
| SDXL 0.2 | 3 | 8 | 13 | 10 | 19 |
| SDXL 1.1 | 5 | 10 | 15 | 13 | 19 |
| SDXL 1.2 | 4 | 9 | 16 | 12 | 24 |
| SDXL 2.1 | 5 | 11 | 16 | 15 | 21 |
| SDXL 2.2 | 3 | 8 | 14 | 11 | 22 |
| SD 1.5 0.2 | 3 | 6 | 11 | 9 | 16 |
| SD 1.5 1.1 | 4 | 9 | 15 | 13 | 18 |
| SD 1.5 1.2 | 4 | 8 | 14 | 11 | 18 |
| SD 1.5 2.1 | 5 | 10 | 15 | 13 | 19 |
| SD 1.5 2.2 | 4 | 9 | 14 | 12 | 19 |
| Stress | 1 | 2 | 3 | 3 | 5 |

## From separate matches to one wiring choice

This is a deduction from the saved range vectors after the run.
Index both axes as zero, plus, minus and infinity. Flatten in row
order starting at zero. Use pairs (5,0), (6,3), (9,12), (10,15),
(1,2), (13,14), (4,8), (7,11) with the second dot added last.
The maximum per-unit rates for the eight prefixes and suffixes
over all ten banks are 9924 and 1708. These rates are four times
the largest absolute row sum of the transformed weights. The
factor four is the support of an activation form.

At six, 59544 fits a signed 17-bit prefix and 10248 fits a signed
15-bit suffix. Shift the prefix left by 15, let the remaining
products add with wraparound and read the low 15 bits as signed.
Subtract that value modulo 2³² and sign-extend the upper 17 bits.
No public mode bits are necessary. At seven, SD 1.5 0.2 needs
18 signed bits at point 5. Even its smallest partner needs 15
bits because 1208 × 7 exceeds 8191. This explains the first
failure of an arbitrary common signed shift for that bank. It
does not exclude nonlinear or column-specific packing.

## Controls and interpretation

The exact integer oracle is direct valid correlation. Each
certified maximum replays ten input tiles including extrema,
a unit probe and five seeded random tiles. At six the full
encoder agrees on 5120 output scalars per bank and on the
stress bank including a direct value of 48384. The stress
test exercises all six radix classes. Dropping parity would
change 511 recovered first dots at the inspected mixed point,
and blindly wrapping all dots to signed 16 bits changes 242.
The independent intervals alone certify only five on that
bank. Six needs a stronger argument such as the parity rule.

All outputs use the same integer weights as their references.
These are range certificates with arithmetic controls, not ten
independent model runs. No task quality, energy or latency is
measured. The decoder must still apply the inverse, and an array
without access to the prefix cannot implement the shift by just
reinterpreting the final word. Revisit when the panel, code ranges
or admissible joint output decoding changes.

## Reproduction

Use the [merged checker](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/2f0242f767a2eab5751739a6d0b63f8f2370f547)
and [workflow](../../../.github/workflows/square-return.yml)
with Python 3.12.16 and NumPy 2.5.4. From the repository root run
`python -B scripts/verify_square_return.py` with assertions enabled.
Only the pinned headers and ten weight ranges are requested. The
checker verifies model revisions, headers and both floating-point
and integer weight digests.
[Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52832671968).
The root output `square-return.json` must match this archive's
SHA-256 `0781df613e95f0c76af7016f5eb439d992c115e1a06b8ad90b94fc23d54698ec`.
The saved matchings and suffix widths are witnesses at each
rule's maximum. The next masks record admissible orientations
at the first rejected peak.
