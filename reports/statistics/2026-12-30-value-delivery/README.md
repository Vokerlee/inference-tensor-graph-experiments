# A value projection and its attention reader choose different routes

[Fixed predictions](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/6dbd08162d4a4b435e5c99bab2568a8201302eba/data/value-delivery-20261230/README.md) ·
[Model](../../../models/tinyvit-11m/README.md) · [Certificate and traces](value-delivery.json) ·
[Integer operators](value-delivery.i8) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52716237311) ·
[Summary check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52716592929)

## What changes

In **both** final TinyViT-11M blocks the routed four-bit path beats
the best whole-head common selection on value peaks. At the output
projection the optimized common path wins by 0.27 and 0.14 percentage
points. Holding the value-optimized common plan fixed would miss both
reversals. Spending the spare bytes on eight-bit fields restores the
routed advantage in the box model. Optimizing those fields for the
output instead of the values changes less than 0.004 percentage points.

The [previous TinyViT result](../2026-12-30-column-packets/README.md)
packed exact sums from narrower inputs. Here the resource limit is the
input to the value product and all four-issue candidates lose information.
The [original probe control](../2026-12-30-tinyvit-return/README.md)
supplies the identical checkpoint and eight unlabelled images.

## Matched matrix interface

One attention window has 49 tokens. Each token has 448 channels. There
are 14 heads with 32 value rows each. Each issue admits 256 fresh bytes
and 128 lanes of up to 256 products. The dense reference uses two
reduction chunks for each of four panels, including one partial panel.
Four-issue candidates require one issue per panel. This prices the
value projection alone. Queries, keys, mixing, output projection, scales,
bias, rearrangement and the cost of partial sums are separate.

- `common_value` and `common_projected` supply 256 complete bytes to all
  lanes in a panel. Each optimizes its own reader across all 1,576,575
  partitions of 14 whole heads into four panels of at most four heads.
  The recurrence fixes the first remaining head, tries its possible
  partners and adds the best suffix. No split heads or cross-input
  transforms. The operator omits terms outside the selected coordinates.
- `routed4` retains two largest W4 magnitudes per consecutive four inputs
  in each row, breaking ties by index. It supplies 448 prefixes in
  224 bytes. Each lane needs 224 products and 112 separate two-of-four
  selections. The six pairs take three direct control bits per group,
  or 42 bytes per row in addition to the 112 bytes of W4 values.
  The weights and selectors are static. A common panel instead needs
  column indices or an equivalent prearrangement.
- `mixed_value` and `mixed_projected` spend the remaining 32 bytes
  on sixteen four-coordinate groups, using full bytes on those
  coordinates. They share that choice across all panels. A bitmap
  of 112 bits can identify these groups. Both fit 256 activation
  bytes excluding the common scale. `routed8` holds the mask fixed
  and uses 448 activation bytes. It is an over-budget control.

The operator comparison grants legal layouts and selection hardware.
The measured programs use dense emulation of masked matrices. They do
not demonstrate four-tick service or an inference speedup.

## Exact box criterion

Each reader's peak is its maximum absolute deviation from the dense
integer operator over independent tokens on the odd grid −255 to 255.
Divide the sum of these peaks by the sum of the reference peak
magnitudes at that reader. Maximizing inputs may differ between scalar
outputs. At the attention output use the same distributions in both
arms, allowing any probability vector independently in each head.

For a head, write V for the value matrix, Z for the delivered matrix
and P for the corresponding columns of the output projection. A full
byte leaves zero unresolved radius. A four-bit prefix leaves 15. For
radius r, the error contribution of an input is

```
r |P V| + (255 − r) |P (V − Z)|
```

using the corresponding column and entrywise absolute values. The
midpoint and residual signs can be chosen independently. The sum of
the head bounds is attained for a single output by sending each head
to its own maximizing token. The checker constructs this witness for
the largest projected peak in every arm. For the value criterion
omit P and sum over value rows. With a common panel an omitted input
costs its full peak and a retained one can be exact. Take the 256
largest peak totals for that group. For the mixed policy take the
sixteen greatest positive group reductions in the expression above.

| Path | Block 0 value % | Block 0 projected % | Block 1 value % | Block 1 projected % |
|---|---:|---:|---:|---:|
| Common by value | 39.1310 | 39.7120 | 39.4245 | 39.8959 |
| Common by output | 39.4252 | 39.4250 | 39.6649 | 39.6428 |
| Routed four bits | 29.2314 | 39.6908 | 29.3205 | 39.7834 |
| Mixed by value | 28.5762 | 39.1332 | 28.6717 | 39.2311 |
| Mixed by output | 28.5800 | 39.1311 | 28.6731 | 39.2278 |
| Routed full bytes, over budget | 24.8083 | 35.9214 | 24.9030 | 36.0199 |
| Independent head choice, optimistic common floor | 36.9057 | 37.4151 | 37.1593 | 37.5411 |

For the routed mask, 579853 and 576326 out of 2809856 output-head-input
coefficients respectively have a larger omitted response magnitude
than the original response. Refinement of that input raises the
corresponding worst error contribution. No group has a negative total
saving over the whole output. A coefficient effect does not establish
a benefit for the aggregate objective.

## Measured disagreement

Intervene in one block at a time. Normalize the full-precision input
as in the model and keep query, key, positional biases and attention
weights unchanged across all paths. The shared input scale is the
window maximum absolute value divided by 255. Round to the nearest
odd code by rounding the zero-based index to nearest even. Use the
same biases throughout. Run the entire remaining network. Each row
reports the norm of the concatenated deviations divided by the norm
of the corresponding dense-control outputs on all eight probes,
in percent. Counts are changed top classes against that same control.

| Block | Path | Projected % | Logits % | Changes / 8 |
|---|---|---:|---:|---:|
| 0 | Common by value | 48.46 | 39.46 | 5 |
| 0 | Common by output | 47.55 | 39.95 | 4 |
| 0 | Routed four bits | 28.94 | 20.10 | 2 |
| 0 | Mixed by value | 28.61 | 19.81 | 2 |
| 0 | Mixed by output | 28.63 | 19.85 | 2 |
| 0 | Routed full bytes | 26.29 | 18.68 | 2 |
| 1 | Common by value | 134.99 | 103.04 | 6 |
| 1 | Common by output | 137.90 | 104.56 | 6 |
| 1 | Routed four bits | 199.00 | 134.46 | 7 |
| 1 | Mixed by value | 185.29 | 133.70 | 8 |
| 1 | Mixed by output | 186.09 | 132.97 | 7 |
| 1 | Routed full bytes | 60.41 | 63.47 | 3 |

The dense control itself differs from the original in zero and one
top class respectively. This is a changed decision count, not an
accuracy estimate. The two tables have different input sets, metrics
and denominators. A probe norm above 100% is compatible with a smaller
peak ratio on the enlarged box. Neither the box choice nor the local
value choice reliably protects the measured output. The unrestricted
score mixtures need not be reachable by the network. Reject a deployment
claim. Revisit only with a method that preserves a mathematically
specified part of what actual mixtures read, or with a different
receiver contract.

## Replay

From the repository root with CPython 3.12.16 and NumPy 2.5.4 run

```sh
python -B scripts/value_delivery.py reports/statistics/2026-12-30-value-delivery
python -B reports/statistics/2026-12-30-value-delivery/summarize.py
```

The [integer checker](../../../scripts/value_delivery.py) recomputes both
decisions from the signed byte file. The file is ordered by block,
then by value matrix and transposed folded projection, then by head,
row and input, with shape (2, 2, 14, 32, 448). It is a modified subset
of the [Apache-2.0 checkpoint](https://huggingface.co/timm/tiny_vit_11m_224.dist_in22k_ft_in1k/tree/47df2afc2abd1405d5917a6ceabf9b921ca3d5ad).
See [license](../../../LICENSE). Row scales are max absolute weight
divided by seven. Multiply each output projection column by its value
row scale, then divide the result by its tensor maximum magnitude
over 127. Round both matrices to nearest even. The common output scale
cancels from the peak ratio. The value probe norm uses the integer
value basis times the input scale, before applying the folded projection.

For inference, use the [workflow](../../../.github/workflows/value-delivery.yml),
[runner](../../../scripts/tinyvit_delivery.py) and [environment](environment.txt).
The source hashes, integer operator digest, unchanged attention and
activation hashes, per-image squared errors and predicted indices are
in the archive. CPU kernels can change floating-point rounding.
