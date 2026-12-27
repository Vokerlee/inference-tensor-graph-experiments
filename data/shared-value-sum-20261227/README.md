# When a shared column sum changes the value product

One fixed test of a row encoder and its limits. Distinguish the
uniform error guarantee from the aggregate error of an operator.
Use only signed magnitudes through 127 on the matrix path.

## Predictions before execution

1. On small integer domains, collisions of opposite value
   vectors will exclude arbitrary decoders of one product at
   the proposed radius. An exhaustive search with independent
   integer arithmetic must attain it. Tiny simplex grids will
   recover the predicted capped-sum optima when the grid
   includes a matching equal-tail witness.
2. On the 128-entry domain, the sum-only selector for two
   rounding choices will respect the bound 18/127 of value
   range. A projected nearest-grid control will reach 16/127
   on a separate witness. Both need just one ordinary dot
   after selection and one shared column sum. Test the signed
   intermediate ranges, correction and a broken decoder.
3. On both archived resolutions the 16-bit fixed-unit selector
   will have **larger** aggregate receiver error than ordinary
   peak coding with a flexible accumulator and division by
   the actual code sum. The latter will exceed the worst-case
   safe sum of 258 on some full tiles. The competing explanation
   is that restoring a mean suffices to make the fixed unit
   competitive even on diffuse weights.

## Controls and decisions

Use every saved probability row and value matrix from the
[earlier receiver comparison](../../reports/statistics/2026-12-27-score-phase/README.md).
No reconstructed logits this time. This is a new arithmetic
question on development data, not a held-out model or image.
Group consecutive keys by 128, maintain exact original block
mass and keep the last incomplete block exact for all controls.
Quantize each full value panel per column by nearest-even signed
peak coding once. Compare to normalized probabilities times
these same decoded values. Separately report their displacement
from original float values. Measure aggregate relative Frobenius
error and per-tile code sums. Do not select any quality threshold.

Compare the best fixed-sum guarantee, a peak-selected bounded
sum, a fixed-unit projected search, and the two-choice selector.
At the peak-dependent unit include plain scaling, division by
the quantized mass, nearest rounding with mean restoration,
and selection with that same mean. Audit a 16-bit sum ceiling
by using a unit inverse capped at 194 for the two choices.
The flexible control may use the full signed byte product range.
Report code sums separately from actual accumulator overflows.

Reject a standalone narrow replacement if prediction 3 holds.
Keep the mathematical result even in that case. No search over
other captures or units. A new recommendation would require
a different resource or quality argument. A count of bit widths
alone is not a timing result.
