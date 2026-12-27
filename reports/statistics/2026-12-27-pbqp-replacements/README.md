# Do measured interactions improve a good initial plan?

[Starting allocation](../2026-12-27-pbqp-uniform/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md).

**Stop this variant.** On each decoder the predicted minimizer equals
the best of the already measured trials. There is no evidence here
that fitting or optimizing a new PBQP adds anything to those probes.

## Test

Start from the optimal unary allocation averaging six bits per element.
Within one group of equal-sized convolution inputs, increase one
precision by two bits and decrease another by two. Keep the two least
expensive legal changes in the original unary score. Keeping the
initial widths is a third option. Each decoder has four groups admitting
a change, including TAESANA where two additional groups have none.
The 81 combinations have exactly the original activation-code payload.

Measure the unchanged plan, all eight single moves and all 24 pairs
of moves in different groups on the original eight calibration images.
For a move x let D(x) be measured decoder MSE, with 0 indicating
no move. Use D(x)−D(0) as a unary and
D(x,y)−D(x)−D(y)+D(0) as the interaction. This interpolates the
33 measured points exactly up to floating-point rounding. Enumerate
all 81 predicted costs. Compare against both an additive model of
the new moves and simply returning the best measured point. Allow
each method to evaluate its proposal and fall back to that point.

## Result

Validation MSE after clipping, in units of 10⁻⁶. The four digits
identify choices in increasing order of group volume. Zero keeps
the initial precision. Positive change is lower MSE relative to the
rerun of the initial plan. Intervals use 5,000 paired image resamples.

| Model | Initial | Additive moves | Best probe and pair model | Choice | Change, % [95%] |
|---|---:|---:|---:|---|---|
| [TAESD3](taesd3.json) | 130.68 | 130.68 | 130.68 | 0000 | 0 [0, 0] |
| [TAEF1](taef1.json) | 193.48 | 198.95 | 194.62 | 1000 | −0.59 [−1.43, 0.32] |
| [TAEQI2_1](taeqi2_1.json) | 198.86 | 196.46 | 196.46 | 2000 | 1.21 [0.05, 2.49] |
| [TAESANA](taesana.json) | 120.14 | 118.15 | 118.15 | 1200 | 1.66 [0.50, 2.93] |

Both fallback policies return the same plans. The 33 measurements
cost 8.4–31.8 s per model versus under 0.6 ms for the fitted search.
All 100 BSDS500 validation images are reused here, so this is a
development comparison. It is not a new independent test. Prior seed
values are archived separately from the fresh runs. Small differences
between runs are why all method comparisons use a single host.

## Replay

[Workflow](../../../.github/workflows/pavt-replacements.yml) ·
[Selection and evaluation](../../../scripts/pbqp_replacements.py) ·
[Run 52117006363](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52117006363)
at `c0b1edd88194675255e04c209748b32b0207c535`. Input hashes are
checked against the linked calibration and validation data.
Each JSON records domains, costs, selected widths and per-image errors.
