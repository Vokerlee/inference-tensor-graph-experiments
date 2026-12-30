# Does the configuration bound survive independent output slices?

[Source operators](../../reports/statistics/2026-12-30-value-delivery/README.md) ·
[Mask observations](../../reports/statistics/2026-12-30-scale-tiling/README.md)

## Decision before checking

Use the recorded W4 value matrices only. Divide the 448 output rows in
their original order into 128, 128, 128 and 64. Use each singleton,
pair and triple of the four fixed slices, without selecting another
partition. The question is whether every set of ten input columns
is independent on these row sets. A sufficient certificate is a real
left multiplier giving an integer product with positive diagonal
strictly larger than the nine largest off-diagonal magnitudes in
the same row, summed. A failed search leaves the property open.

Predict that all four triples of slices will pass in both blocks.
A stronger prediction is that even the individual 128-row slices
pass. Keep every failure, including the 64-row slice. Use a single
fixed projection algorithm for at most 128 updates. Stop on a
verified certificate. Check exact integer inequalities again from
the saved multipliers without using the search.

## Why this test

Two chunks of 256 byte positions can cover at most 512 incidences
per mode. For 448 inputs this leaves 64 spare positions. In the
two-assignment graph a tree without a singly attached position
saves one slot. Every such tree has at least two vertices because
no target column is zero. At least 384 trees are required. Their
total vertex count in excess of two each is at most 128.
If every ten columns are independent, at most 14 trees can have
dependent labels. A change of scale on one quarter creates a deficit
of 16 positions. Even treating all 14 exceptional trees as free
savings cannot close the gap. This certificate applies to any
binary mask comparison with an unbalanced threshold split.

## Comparison

For each certified subset, require the product of its per-slice
joint choice counts to cover four configurations in the first
block and seven in the second. Those minima follow on the observed
mask sets under the full code-domain requirement. Include the
already verified full matrix. Charge each slice for two disjoint
banks, each containing at least one matrix. Use the best bank
balance at every total to get a necessary bound. Also report
the weaker result for unrelated input programs by slice, using
only certified singletons. Independent-bank counts do not price
coefficient generation, overlap, hardware time or task quality.
