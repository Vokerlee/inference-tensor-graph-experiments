# Two ordinary reduction chunks against a split scale path

[Frozen test](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/33408a407be5e9c04d21a340f0195fe617c9c634/data/scale-tiling-20261230/README.md) ·
[Measurements](scale-tiling.json) · [Environment](environment.txt) ·
[Hosted CPU check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52748093785) ·
[Model card](../../../models/tinyvit-11m/README.md)

## Decision

The exact two-chunk obstruction appeared in **each of 16 windows**.
All shifted products agreed with both a three-chunk ordinary program
and a two-chunk split program. The stronger quality prediction failed.
Against the best ordinary pairing, the shifted program raised logit
squared error by 46.6% in block 0 and lowered it by 20.6% in block 1
with weights held fixed. Against the original model the ordinary
pairing won in both blocks. Therefore minimum capacity for one
specific arithmetic does not settle the deployment choice.

The [earlier value experiment](../2026-12-30-value-delivery/README.md)
supplies both trained integer operators, the same checkpoint, eight
unlabelled inputs, attention hashes and baseline classifier hashes.
Here no columns are pruned. The changed variable is the activation
grid before the value projection. These are paired interventions
on the same capture.

## Capacity under exact arithmetic

Each of the 49 tokens per image has 448 inputs in four contiguous
quarters of 112. Use the maximum absolute input M of a token and
the common step M/254. A quarter with peak above M/2 uses gain
2, otherwise 1. Bit i in the mask is set for gain 2 in quarter i,
starting at bit zero. Codes round to nearest even on [-127,127].

| Block | Determinant mod 65521 | Masks on 392 tokens | Distinct one-bit pairs | Windows with a pair |
|---|---:|---:|---:|---:|
| 0 | 37565 | 4 | 3 | 8 / 8 |
| 1 | 13648 | 12 | 20 | 8 / 8 |

Both nonzero residues certify full column rank. The all-large mask
15 accounted for 373 and 235 tokens respectively. The other masks
were less frequent but posed a capacity requirement within a window.

A single differing bit changes one group of 112 while leaving
336 coordinates unchanged. The two-mode bound in the frozen test
applies to a program that supports **all codes allowed by those
masks**. There is room in every quarter for another coordinate to
fix its peak. Observing two masks does not prove that the measured
tokens alone require this capacity.

Three ordinary chunks reproduce every shifted integer product.
Write a, b, c and d for the four gains. Give the first three groups
their own chunks with gains a/2, b/2 and c, and stationary weight
multipliers 2, 2 and 1. A fourth-group code q travels as two bytes
u and v in the first two chunks with weight multipliers 1 and 3.
They satisfy

    a u + 3 b v = 2 d q.

Choose v nearest to 2 d q / (3 b) among allowed bytes, restricted
to even values when a = 2 and b = 1. Solve for u exactly.
All 4,080 scalar cases passed, including the redundant all-small
mask. The three chunks use 224, 224 and 112 slots. The largest
weight magnitude is bounded by 21, so the construction can require
wider storage than the four-bit source. Two split chunks instead
use 224 positions each with a separate binary shift on each half.
Both programs were checked against direct integer multiplication
on every retained token.

The assumed ordinary program uses one shared gain and one activation
assignment per partial vector across all output tiles. At 128 outputs
per issue the exact constructions take 12 and 8 matrix issues per
token respectively. These counts omit peak reduction, routing,
table lookup for u and v, coefficient loading, alignment and the
extra scale-and-add path. They do not predict device time.

## Receiver comparison

For each intervention the rest of the model is unchanged. The main
reference feeds unrounded normalized inputs to the W4 value and
folded W8 projection. Queries, keys and probabilities remain fixed.
Each ordinary pairing uses its own absolute maximum per pair and
token. For example, 03–12 joins quarters 0 and 3, then 1 and 2.
Separate uses four independent maxima. Shift uses four binary gains
and the single token peak. Global uses just that peak.

Entries are sums of squared differences over eight images. P is
the attention output after projection, L the full classifier logits.
Columns ending in orig compare L with the floating checkpoint.
The other columns compare with unrounded inputs at fixed integer
weights. Compare within each column only.

| Activation step | Block 0 P | Block 0 L | Block 0 L orig | Block 1 P | Block 1 L | Block 1 L orig |
|---|---:|---:|---:|---:|---:|---:|
| Global | 38.444 | 0.14168 | 42.336 | 1601.15 | 45.325 | 569.11 |
| 01–23 | 26.402 | 0.09664 | 42.028 | 801.12 | 20.365 | 566.96 |
| 02–13 | 25.467 | 0.09098 | 42.028 | 753.27 | 19.464 | 539.58 |
| 03–12 | 25.056 | 0.07988 | 41.767 | 855.09 | 25.248 | 558.62 |
| Shift | 32.523 | 0.11713 | 41.926 | 615.10 | 15.458 | 558.74 |
| Separate | 18.001 | 0.07428 | 41.736 | 387.41 | 10.052 | 549.82 |
| Unrounded | 0 | 0 | 41.849 | 0 | 0 | 551.60 |

In block 1, Shift loses at the input to 02–13 (1.027 versus 0.971)
but wins at P and L. The latter win disappears with the floating
reference. If w is the logit difference from replacing the weights
alone and a the additional change after rounding the input, the
squared error is ‖w‖² + ‖a‖² + 2〈w,a〉. The cross term is approximately
−31.48 for 02–13 and −8.31 for Shift. This accounts for the reversal
without assuming unbiased errors or a linear network. It does not
identify a unique internal cause. Reopen the hardware claim with
matched final quality, a justified serving cost and a control that
can change implementation by block.

## Replay

From the repository root in the [pinned CPU environment](../../../.github/workflows/scale-tiling.yml),
keep the previous report directory with its integer file and JSON in place.

```sh
export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2
python -B scripts/scale_tiling.py
python -B scripts/scale_tiling_summary.py scale-tiling.json
```

[Runner](../../../scripts/scale_tiling.py) ·
[Summary](../../../scripts/scale_tiling_summary.py)

The hosted replay required AVX2. Native AVX512 failed the unmodified
logit digest before any result was accepted. Use the workflow's
AVX2 fallback environment for both the original and modified passes.
The runner checks the previous operator bytes, attention probabilities
and unmodified classifier logits before accepting the comparisons.
Probe order, predecessor digests, mask sequences, per-image squared
errors and decision labels are in the record. The integer identities
use exact equality. All error comparisons use strict inequalities
on pooled sums. No task accuracy threshold is implied by these inputs.
