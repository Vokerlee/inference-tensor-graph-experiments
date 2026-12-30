# Do the QKV projections require mixed input widths?

[Fixed weight fingerprints](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/3d6503270879aeb34cb85cafedc0524ffd0fd9df/reports/statistics/2026-12-30-tinyvit-return/tinyvit-return.json)

## Decision fixed before measurement

Use all six 768 by 256 pointwise projections of TinyViT-11M stage
index two, quantized to the same signed W4 rows as the earlier study.
Do not subsample rows or change channel order. The prediction is that
for **all six** blocks, tying the width over each consecutive group
of 32 channels excludes any saving for binary widths, whereas **at
least one** block admits an independent binary assignment eliminating
a full 256-byte payload unit over 196 positions. Retain all failures.
The arbitrary-alphabet control has no predicted sign.

## Contract

The input domain for this hardware question is the entire byte grid
of 256 levels in every channel. It includes the additional signed
endpoint relative to a symmetric 255-level source. Costs are for
one static setting repeated over the 196 positions. The baseline uses
16 equal intervals of 16 levels and midpoint reconstruction. Keep
each output row's maximum absolute error at or below its own baseline
maximum. In grid steps the maximum is 7.5 times the absolute row sum.
Matching this bound does not require the same response on each input.
The scale of a weight row cancels. No labels or inference timings enter.

Test binary intervals from one to 256 levels and the full menu of
integer intervals. Independently encode the 196 positions of each
channel in a fixed record, rounded up to whole bits. Combine records
without further padding. Grouping ties the interval sizes, not the
contents or the record addresses. The upper bound for the full menu
of untied channels also applies to arbitrary local channel encoders,
since each row uses only one coordinate per channel record.

## Verification and stopping

For interval sizes d the row inequalities are |W|(d - 16) <= 0.
A nonnegative vector y of row multipliers gives an upper bound by
summing, over groups, the largest label saving minus the weighted
row penalty of that group's choice. Check these bounds with integer
multipliers and upward-rounded logarithms. An actual assignment
must satisfy every original inequality and pay for whole records.
The linear solver proposes multipliers and fractional assignments.
Use only checked bounds and verified feasible assignments as claims.

Classify zero achievable bit savings, a full payload unit saved,
or remaining uncertainty. A full reference tensor has 98 units
of 256 bytes. Count the aggregate payload only. No timing, layout
or quality claim is implied. No other shapes or applications will
be selected after inspecting the result.
