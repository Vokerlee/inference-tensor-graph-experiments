# When a whole layer offers simpler pairs than a projection grid

[Predictions](../../../data/shared-dilation-20261230/README.md) ·
[Integer replay](../../../scripts/shared_dilation.py) · [Results and output hashes](shared-dilation.json)

## Scope and decision

[Huang et al., Figure 4 and Algorithm 1](https://arxiv.org/pdf/1908.09443)
share a 3 by 3 kernel across rates 6, 12 and 18. We use that branch
geometry with unit stride and same zero padding. The map sizes, input
values, weights, quantization and execution rules are analytical test
conditions. No claim concerns the accuracy or latency of the trained model.

The two outer rates can embed a grid by viewing each 9 by 9 patch at
spacing six as nine subtiles of three by three positions. One branch
uses a subtile per output and the other takes the same position in
each subtile. Only 36 complete groups with disjoint output requests
fit on 65 by 65. At most nine guaranteed issues per group gives
324. Instead, use the common centre in the original three branches.
Among three odd-length requests, at least two of their two-valued
window steps agree. Sharing just that product guarantees 841 saved
issues on this map. Retain the grid theorem for its isolated contract.
Reject it as a reason to require special routing for this whole layer.

## Predicted counts and independent checks

One issue holds two tap vectors of four channels for a single output
filter. The baseline omits padded products and rounds each request
up to a whole issue. The fixed construction pairs odd-length requests
at rates 12 and 18 with distinct odd requests at 6. Every paired
tap uses the same filter offset and physical source. The augmenting
path control builds edges independently from those two identities.

| Map | Independent issues | Sites with three odd requests | Static pairs predicted | Maximum to rate 6 | Disjoint full grids |
|---|---:|---:|---:|---:|---:|
| 33 × 33 | 8,847 | 9 | 90 | 90 | 0 |
| 65 × 65 | 46,671 | 841 | 2,522 | 2,522 | 36 |
| 33 × 65 | 20,166 | 87 | 456 | 456 | 0 |
| 72 × 72 | 59,040 | 1,296 | 3,600 | 3,600 | 72 |
| 73 × 73 | 60,927 | 1,369 | Full assignment impossible | 3,721 | Outside test |

On the last map the two larger rates demand 3,770 pairs and only
3,721 first-branch requests are available. No integer replay was
planned beyond the first four cases. The matching optimum is for
assignments to rate 6. It is not a bound for unrestricted arithmetic.

The [first checker](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52796569763)
incorrectly assumed that equal anchor residues preclude disjoint
outputs on all map sizes. At 72 the difference (18, 6) permits
disjoint outputs on both branches. The final checker solves the
anchor conflict problem separately per residue, without changing
the predictions. The predicted counts pass.

## Numerical controls

The standard program uses step 4 up to peak 28 and 8 above, with
nearest-even rounding to codes from −6 to 6. The first two controls
share only equal steps. The third uses the smaller of the two steps
for the shared tap alone and preserves all other terms. It uses
a separate gain on that return. The direct computation of each
corresponding program agrees at every output before byte rounding.

| Map | Centre pairs saved | Fixed pairs saved at equal steps | Fixed pairs saved with separate gain | Bytes changed by separate gain / branch outputs |
|---|---:|---:|---:|---:|
| 33 × 33 | 46 | 59 | 90 | 6 / 3,267 |
| 65 × 65 | 1,270 | 1,570 | 2,522 | 165 / 12,675 |
| 33 × 65 | 226 | 301 | 456 | 22 / 6,435 |
| 72 × 72 | 1,814 | 2,256 | 3,600 | 178 / 15,552 |

Each saved pair removes one issue. The first two columns are
alternatives, not additive. Both retain every original output.
The separate gain never increased local absolute reconstruction
error, including an exhaustive check on the eligible quarter grid.
But on two unit-weight terms with inputs 5 and 3 the reference
sum 8 is exact after step-8 rounding. Using step 4 for the first
term gives 4 instead. With bias 57 and divisor 128 this changes
the rounded byte from 1 to 0. No monotone network quality follows.

## Reproduction and limits

At [e8f985731ee4](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/e8f985731ee47849b70b1ec7a670ba20fa4ae83e)
run `python3 -B scripts/shared_dilation.py` from the repository root
with CPython 3.12.16 and assertions enabled. The standard library
generates quarter-grid inputs and signed filter taps with seed 1401
per shape. The [hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52796696449)
produced `shared-dilation.json` with SHA-256
`27d420476fb25641bb810e6daf7ab36da7a65e25e6120ec8081880ba4facd245`.

The shifted taps may require remote updates or buffering. No bank
capacity, vector costs, normalization, live model or physical speed
was measured. Reopen for service or a stronger numerical contract.
