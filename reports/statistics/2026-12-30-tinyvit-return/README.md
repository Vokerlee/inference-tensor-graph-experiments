# Can a shared activation keep two return fields independent?

[Frozen predictions and static proof](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/b8a91ec81dbf76baddbcf5d6ae992edb65e65501/data/tinyvit-return-20261230/README.md) ·
[Rules](../../../scripts/return_port.py) · [Inference](../../../scripts/tinyvit_return.py) ·
[Observations](tinyvit-return.json) · [CPU environment](environment.txt) ·
[Run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52700844284)

## Decision

An absolute sum from each half of a token was enough to admit every
tested TinyViT projection to a single pass with two 16-bit return
fields. A static guarantee for arbitrary A8 vectors fails on some
columns in every block, even with arbitrary balanced input placement.
The scalar test matches the issue count of a full 32-bit sum on this
trace. The reason to investigate the test is retaining independent
halves when a full reduction across them is expensive.

The [spatial service model](../2026-12-30-staged-service/README.md)
uses two separate results for different spatial terms. This study
asks if the same fields can also serve a dense projection. It uses
a different model and no spatial transforms or bank schedule.
The [MobileNetV2 test](../2026-12-26-mobile-scale/README.md) predicts
a scale. Here scaling has already happened and we bound partial sums.

## Transfer and controls

Use the [TinyViT-11M card](../../../models/tinyvit-11m/README.md)
for graph, checkpoint and input identity. All six 256-input layers
produce 256 queries, 256 keys and 256 values per spatial position,
counting scalar coordinates across heads. Compute QKV together in
six panels of 128 outputs in checkpoint order. The two halves each
issue 128 signed activation codes and use four-bit weight codes.
The full reference preserves the integer dot product, then applies
the two scales and bias. The guarded model performs its own forward
pass, including all previous quantized projections.

For each panel, test both sums of absolute input codes against
limits derived from the sorted absolute weights. When either test
fails the same weights process the low and high base-16 digits in
two issues. The control with all weights seven and activations
±127 exercises that path. No inference row triggered it.

| Third stage block, zero based | Q, K, V columns individually excluded for any balanced partition | Native columns needing two passes | Reordered columns needing two passes | Vectors containing both signed endpoints |
|---|---:|---:|---:|---:|
| 0 | 1, 6, 1 | 20 | 18 | 29 |
| 1 | 9, 22, 12 | 79 | 81 | 24 |
| 2 | 14, 10, 12 | 83 | 86 | 12 |
| 3 | 19, 12, 7 | 86 | 93 | 12 |
| 4 | 19, 20, 18 | 129 | 125 | 12 |
| 5 | 32, 20, 30 | 179 | 170 | 20 |

The first column of counts is a sufficient exclusion from the
full-box proof, not an optimum. Each of the other placement counts
uses a gcd-normalized comparison on its actual halves. The common
reordering sorts input channels by total absolute weight and deals
successive pairs in alternating order. Every block and every panel
in both placements still has at least one failing column. The last
column counts occurrences of −127 and 127 in the same vector, out
of 1568 vectors per block. An endpoint absence guarantee alone
cannot be assumed.

## All three predictions passed

- Six blocks exclude at least one column even with a separate
  permutation per column, against a minimum prediction of four.
  These 264 exclusions already hold for individual columns. They
  do not prove an additional penalty from sharing a layout.
- All 56,448 row-panel pairs passed the mass test against a prediction
  of at least 90%. Every image and every block passed completely.
  The squared norm bound and oracle based on actual partials also
  passed all 56,448. The extra statistic never improved admission.
- For 1568 rows and 4608 projected coordinates across the blocks,
  even fractional packing of the mandatory second passes gives
  1568 × (4608 + 264) / 128 = 59,682 issues. This comparison
  charges no input rearrangement and allows packing across rows.
  The guarded count is 56,448. The two feasible static policies
  paying for a second pass of each failing native panel use
  112,896 each. A full merged reduction uses 56,448.

The static exclusion assumes one fixed pair of independent scalar
messages per single-pass column, and exact dot recovery over the
operator domain. One input half can be fixed at an endpoint while
the other ranges freely. Neither reachability from the previous
normalization nor failure of a static inter-column codec follows.
The difference of 3234 issues is a certified margin in the declared
comparison. It is not a measured runtime improvement.

## Cost and output checks

Two unsigned 14-bit reductions per token and two comparisons per
panel suffice. For six panels, thresholds use 168 bits per block.
A packed decision mask needs six bits per row, or 147 bytes per
196-row image in one block. The test can be accumulated when codes
are written. An extra scan or a reduction that stalls issue can
remove the margin. At one issue per tick the margin allows an
average of 3234 / 9408 = 0.34375 additional serialized ticks per
token across the six layers. Each fallback adds 256 operand bytes,
512 return bytes and a reconstruction update. A one-cycle result
assumes a receiver capable of accepting both fields at that rate.

The integer reference and guarded projection matched at every dot
product. Final FP32 logits were elementwise equal on all eight images. Against the unmodified
model the largest absolute logit difference on an image ranged
from 0.391 to 1.406. The highest-ranked class changed on the
astronaut and gravel images. The change comes from the chosen
W4/A8 path. These eight probes cannot estimate task accuracy.
No baseline was run on an accelerator. The hooks compute unused
floating-point results and diagnostic controls on CPU.

## Replay

From the repository root in an isolated CPython 3.12.16 environment,
use the [pinned workflow](../../../.github/workflows/tinyvit-return.yml)
or the captured CPU environment.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r reports/statistics/2026-12-30-tinyvit-return/environment.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -B scripts/tinyvit_return.py
```

The runner fetches hash-checked files under `tinyvit-inputs/` and
writes `tinyvit-return.json`. Inspect the summary first. Floating
point kernels can change input digests on another CPU. The exact
integer checks run on the values of each replay. The recorded
workflow ran the same tree as the prediction commit. An earlier
setup attempt used a truncated checkout revision and reached no
test code.

Reopen for a documented change to the admissible activation domain,
a stronger static coding or service comparison, or a different
receiver that can consume compressed sums directly.
