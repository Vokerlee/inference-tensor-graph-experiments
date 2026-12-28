# Precision choices and information requirements

[All 4,320 cases](alphabets.json) · [Calculation](../../../scripts/layout_alphabets.py) · [Independent policy tests](../../../scripts/layout_alphabet_check.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52314304696)

A controller advertises the same nonempty set of precision masks at every
block. A word can contain any sequence from this set. Prices, initial layout,
terminal conversions and available kernels are unchanged. Recompute the best
possible dispatcher for each known profile and set. The offline choice for a
specific word stays unchanged when the controller restricts the other words.

Each key lists the allowed masks. Peak counts future requests when no hint
is supplied. Messages count initial codewords required at zero preview. For
ResMLP, 0 means FP32 throughout, 2 requests INT8 on channel expansion,
4 on projection and 7 on all three products. Each pair permits exactly
4,096 words over 12 blocks.

| Masks | Peak 2 A | Messages 2 A | Peak 2 B | Messages 2 B |
|---|---:|---:|---:|---:|
| 0,7 | 1 | 4 | 2 | 2 |
| 0,2 | 3 | 9 | 2 | 14 |
| 0,4 | 3 | 9 | 3 | 12 |
| 1 through 7 | 0 | 1 | 0 | 1 |
| 0 through 7 | 3 | 64 | 3 | 64 |

In both original two-thread captures, 512 of the 4,096 projection-only
words require three future requests. When toggling the entire block, no
word needs three. In 2 B, changing from expansion to projection increases
the required preview but decreases the message count. The two counts
round to four bits. Switching from expansion to whole-block control keeps
the same two-request limit but reduces the required message from four bits
to one.

The effects depend on the input prices. On all six later two-thread
ResMLP captures, the 0,4 choice allowed immediate decisions. Retain the
[capture chronology](chronology/README.md) with the table. MobileNetV2
needed no preview for any of the 15 choices of mask set on 16 captures.
These are finite counts, with no sampling distribution over precision
plans and no claim about model accuracy.

## A two-request budget

Keep both 0 and 7. Use one fixed set of masks across the 16 known
ResMLP captures, with a separate dispatcher for each price table.
The unique largest set at delay two is **0, 3, 5, 7**. Retain all
three precision bits in their original positions. A dense encoding
of the admitted choices would require only two bits per block.

The policy compiler supplies an upper certificate for each capture.
For the converse, these conflicts use only 0 and the stated mask.

| Capture | Other mask | Forced exit after block | Only differing block |
|---|---:|---:|---:|
| Second later two-thread capture | 1 | 5 | 8 |
| 2 A | 2, 4 or 6 separately | 7 | 10 |
| 2 B | 7 | 10 | 12 |

The first two rows exclude every omitted mask. The last row proves
that even the required pair cannot support delay one. A new profile
requires another check. This controller limits legal precision choices,
with no accuracy guarantee for the remaining words.

## Reproduction

Use Python 3.12.16 with the standard library from the experiment root.
Run `python3 -B -S scripts/layout_alphabets.py reports/statistics/2026-12-28-layout-dispatch/alphabets.json`
to reconstruct the report, including the direct word enumeration for
whole-block control on the eight original profiles. Run
`python3 -B -S scripts/layout_alphabet_check.py` to check compiled
policies for all binary mask repertoires and the mathematical construction
at even lengths through 16. The verification reads the original price captures.
