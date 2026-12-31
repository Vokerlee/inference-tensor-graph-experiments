# Do flexible lanes buy anything beyond skipping zero channel groups?

Use the frozen inputs of the [independent group comparison](../../reports/statistics/2026-12-31-grouped-digits/README.md).
Fail if layer labels, work totals in any layout, or terminal digests change.
The integer products were verified in that comparison. Here check task
assignment, mask consumption, two live records and the exact joint bound.
No product is requantized. Timing is a model of selected convolution sites.

## Decision fixed before execution

For each decoder compare the charged 40-link array against the best
fixed-group layout chosen freely per tap, granting the latter free
zero skips, unlimited queues and no merge time. Use the maximum group
work and 72-tick staging floor. Give the cyclic schedule only adjacent
groups, charge six ticks above each interval and 216 additional ticks
per layer for ordering. Keep the existing common charges on both.
If the charged schedule fails to beat this lower bound, do not claim
separation. Report individual image reversals and the per-tap margin.
Compare separately with the column path and the wider native menu.

No layout search, threshold tuning, new images or accuracy claims.
The 40-link construction assumes local copies, variable selection
of the next eight available digits, independent reads and addressed
retirement. A carry is consumed in the very next tick. The small
record may finish before the larger. There is no frequency claim.
