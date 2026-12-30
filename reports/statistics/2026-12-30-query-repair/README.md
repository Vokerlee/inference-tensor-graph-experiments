# How much attention error can one correction per window remove?

[Decision before running](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/6e25c5a0353cdeec3b96e93c33fc8cd6719a88cb/data/query-repair-20261230/README.md) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52718672308)

Across the eight frozen TinyViT inputs, a single output vector shared
by all 49 queries accounts for **73.61% and 94.69%** of squared error
in the two final attention blocks, respectively. The second figure
exceeds the predicted majority. Weighting each head by the attention
mass received at each source token beats both early centering and
uniform restoration on projected outputs and logits in both blocks.
The measured shifts differ from the directly computed optimal shifts
by at most 9.3e-7 in norm relative to the original projected error.

## Paired observations

Each pair of percentages gives the relative L2 error of the projected
attention tensor and of final logits against dense quantized execution.
Pool squared norms across eight probes before taking a square root.
The last two columns count changes of the predicted class against the
same dense execution and against the original model, respectively.

| Final-stage block | Route | Attention (%) | Logits (%) | vs dense /8 | vs original /8 |
|---|---|---:|---:|---:|---:|
| 0 | dense | 0 | 0 | 0 | 0 |
| 0 | routed4 | 28.94 | 20.10 | 2 | 2 |
| 0 | uniform | 32.26 | 24.76 | 2 | 2 |
| 0 | center_first | 32.06 | 24.78 | 1 | 1 |
| 0 | shared_profile | 19.47 | 12.26 | 1 | 1 |
| 0 | score | 14.87 | 7.44 | 2 | 2 |
| 0 | digits | 14.87 | 7.45 | 2 | 2 |
| 0 | one_byte | 14.94 | 7.46 | 2 | 2 |
| 1 | dense | 0 | 0 | 0 | 1 |
| 1 | routed4 | 199.00 | 134.46 | 7 | 7 |
| 1 | uniform | 198.35 | 132.45 | 7 | 7 |
| 1 | center_first | 113.63 | 97.65 | 5 | 5 |
| 1 | shared_profile | 71.10 | 63.99 | 4 | 5 |
| 1 | score | 45.86 | 26.23 | 1 | 2 |
| 1 | digits | 45.86 | 26.23 | 1 | 2 |
| 1 | one_byte | 46.67 | 27.36 | 1 | 2 |

The first block is a counterexample to selecting by pooled norm
alone. Centering first changes fewer decisions than the optimal
constant shift even though the residual norm more than doubles.
The optimality statement fixes the sparse branch. Re-encoding
centered activations changes that branch.

These are paired interventions on unlabelled probes from one model.
There is no task accuracy estimate. Even the best constant shift leaves
45.86% projected error in the second block. A drop in disagreement
does not establish that the remaining error is acceptable.

## Cost still to account for

The head-specific response uses 14 profiles of 49 entries and
14 × 49 × 448 = 307,328 multiply-accumulates to form weighted inputs
per window. It needs the original activations after the scores are
known, access to the full dense value weights and accumulation of
sparse output means. Uniform restoration does not require the scores.
The hosted implementation computes references and all controls.
Its wall time cannot establish an inference speedup.

## What was computed

Use the [same two blocks, probes and integer reference](../2026-12-30-value-delivery/README.md).
Keep the query and key path, weights, output scale and top-two
coefficients of each four unchanged. Intervene in one block at a time.
The 448 input components use the same odd grid. The routed path sends
their four-bit prefixes. The previous checkpoint, original logits,
activation indices, attention probabilities and both reference logit
hashes must match before reading the result.

For each query q let e(q) be the dense projected output minus the
routed output. Subtracting the query mean from the errors removes
exactly 49 times the squared norm of that mean. This is the best
possible energy gain from one constant shift. The dense token product
is used only to establish the reference and measure this ceiling.

A source vector x(t) belongs to token t. The mean probability received
by t in a head is the average of its attention probabilities over the
49 queries. Weight the original inputs by these means, apply the
dense value matrix of that head once and subtract the mean of the
already computed sparse head outputs. Add the resulting vector before
the output projection on every query. Since values are linear in the
input and the projection is shared by queries, the result coincides
with the optimal shift in real arithmetic.

| Archive name | Data made available to the route |
|---|---|
| `dense` | All original byte codes and dense W4 values, the reference. |
| `routed4` | Two retained weights per four inputs and four-bit activation prefixes, no repair. |
| `uniform` | Restore the mean local value error with one dense product on the uniform mean of the original inputs. |
| `center_first` | Remove the mean input before coding residuals on a new four-bit range. Add the dense response of the mean. This needs a new range and another pass. |
| `shared_profile` | Restore local value error averaged with one common profile, the mean probability mass across heads. |
| `score` | Use each head's actual received mass and subtract its measured mean sparse output. |
| `digits` | Use score rows rounded to integer mass 255 only for the correction. Accumulate exact aggregate numerators with three signed digits. |
| `one_byte` | As above, but round the aggregate to a single original-grid activation code per component. |

The integer controls preserve the original mixing in the main branch.
They approximate the correction only. The three-digit implementation
checks each numerator product against a wide integer reference.
The one-byte control is a separate rounding point. The final projection
and downstream model use floating-point arithmetic.

## Reproduction

From the repository root, replay the stored aggregates with

```sh
python3 -B scripts/query_repair_summary.py reports/statistics/2026-12-30-query-repair/query-repair.json
```

For the complete calculation use the [hosted workflow](../../../.github/workflows/query-repair.yml),
[runner](../../../scripts/query_repair.py), [pinned environment](environment.txt)
and [TinyViT model card](../../../models/tinyvit-11m/README.md).
The [record](query-repair.json) includes the parent hash, squared
errors for each probe, class indices, mass hashes and checks of the
projection identity. The runner also requires the parent JSON.
No second copy of the input model is stored.
