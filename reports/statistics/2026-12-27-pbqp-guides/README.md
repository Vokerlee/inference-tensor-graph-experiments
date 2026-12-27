# Which parts of the residual bound matter?

[Proof, solver and frozen input](../2026-12-27-pbqp-squares/README.md) ·
[How the alternatives were made](../2026-12-27-pbqp-rotations/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

The same 66 sampled row problems retained their objective value and
selected labels under all four compensated searches. Dropping the
integer correction on the coarse guide gave a strictly worse solution
in 25 cases. With the original guide, dropping the correction changed
ten assignments but none of the 66 integer minima. The two effects
would be indistinguishable from an assignment mismatch count alone.

## Controlled comparison

Use one frozen row per layer per decoder. All variants start from
the same nine proposals and the best of nine descent results. The
counters below sum calls to the same depth-first routine, including
the root of each row. The original costs determine all comparisons
after correction. There is no refitting of weights or inference.

| Guide and search | TAESD3 prefixes | TAEF1 prefixes |
|---|---:|---:|
| Physical guide, skip identical alternatives | 2,304,546 | 1,069,067 |
| Physical guide, keep identical alternatives | 3,077,722 | 1,908,559 |
| Coarse physical guide, skip identical alternatives | 94,838,341 | 66,164,539 |
| Diagonal completion, skip identical alternatives | 1,281,162,455 | 1,226,529,467 |

Duplicate removal helps, but accounts for only part of the pruning.
The quality of the factor changes how much of the loss is determined
by an early prefix. Every tested guide still supports an exact search.

## How to change the guide without changing the problem

In the coarse control, divide the original integer vectors and
center by the smallest common power of two that lets all entries
round to magnitudes at most 127 under the conservative peak bound.
Then multiply back by that power. This simulates lower resolution
without changing the original objective scale. The solver still uses
64-bit arithmetic. No lower memory traffic or hardware gain is implied.

In the table-only control the starting alternative is zero at each
position. Put half of each nonzero-label interaction into opposite
off-diagonal blocks of a symmetric matrix A. Let λ be the maximum
of one and −1.25 times the smallest eigenvalue of A. Factor A + λI.
Choose the linear coefficient for each indicator as half its unary
cost less λ/2. Squaring a Boolean indicator gives the same indicator,
so the added diagonal is compensated exactly in real arithmetic.
Quantize this guide and apply the same integer correction as before.
The result is a valid bound constructed without the underlying
convolution. Its weaker pruning is a comparison to this completion
only. It does not show that no table-only method could match the
physical guide.

## Is compensation needed?

Optimize the rounded square by itself and rescore its minimizer on
the target integer table. This changes the search objective, not
just the lower bound. Report a loss only if the resulting integer
score is strictly greater than the recorded optimum.

| Uncorrected guide | Decoder | Assignments changed | Strict losses | Largest gap in integer units |
|---|---|---:|---:|---:|
| Original | TAESD3 | 5 | 0 | 0 |
| Original | TAEF1 | 5 | 0 | 0 |
| Coarse | TAESD3 | 14 | 14 | 493,075,806 |
| Coarse | TAEF1 | 11 | 11 | 152,080,570 |

Multiply the gap by 10⁻¹² to return to the units of the calibrated
row loss. A gap does not bound the generated-image error. The
single-run timing fields in the raw archives are diagnostics. The
comparison above uses counts, independent of host timing.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52156261316) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/7954f51aaca7a8393e46e8f3ea7d67740bdcd151/.github/workflows/pavt-guide-test.yml) ·
[Controls](../../../scripts/pbqp_guide_controls.py) ·
[TAESD3 results](taesd3/guides.json) · [TAEF1 results](taef1/guides.json).
