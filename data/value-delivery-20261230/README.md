# Does the preferred value route survive an attention block?

## Fixed decision

Use both final 448-wide attention blocks in the [TinyViT-11M card](../../models/tinyvit-11m/README.md).
The [earlier return comparison](../../reports/statistics/2026-12-30-tinyvit-return/README.md)
addressed 256-wide layers and exact sums. Here only the value path
changes. A token contains 448 centered byte codes. An issue supplies
at most 256 bytes to 128 lanes of at most 256 products each. Four
issues permit four whole-head panels with 14 heads of 32 rows.
The tail still consumes one issue. Compare an eight-issue dense reference
with four-issue candidates, excluding queries, keys and output projection
from these counts. No latency or accuracy claim follows from this budget.

Before executing, predict that routed 2:4 weights with four-bit activations
beat the best common byte selection on aggregate value error in both
blocks. Predict that this ordering fails in at least one block after
mixing and output projection. A tie is not a strict win. Report both
blocks and both comparisons even if neither prediction holds. Compare
the value-only and downstream allocations even if they coincide.
Do not add layers or retune pruning to obtain a reversal.

## Operator and controls

Quantize each value row by nearest even to signed magnitude seven.
Fold its scale into the corresponding column of the trained output
projection. Code that matrix to signed magnitude 127 using one tensor
scale. Biases are constant and common to all arms. Both sets of integer
weights are frozen. Use the independent odd grid from −255 to 255 in
doubled units. Compare with the dense W4 value branch at that grid,
using the same output weights and unchanged attention in each arm.

- Common byte delivery chooses at most 256 coordinates for all rows
  in each issue. Solve the optimal partition into four whole-head
  panels of at most four heads and the optimal common coordinates per
  panel, separately at the value reader and at the projected reader.
  A head may move but may not split between issues. Include an
  optimistic lower bound with each head given its own choice.
- Routed delivery retains the two largest absolute W4 coefficients
  per four consecutive inputs in each row, breaking ties by index.
  It sends all 448 four-bit prefixes in 224 bytes. Count 224 terms
  per lane, 112 independent pair selectors, and six possible pairs
  per group. No uncharged claim about implementability or speed.
- Spend at most the remaining 32 bytes on sixteen four-coordinate
  groups upgraded from four to eight bits. Use one static choice
  for all panels, once by value cost and once by projected cost.
  Skip nonpositive gains. Indices break ties. Compare the projected
  choice with the value choice and with a 2:4 control at full A8
  outside the one-issue byte budget.

## Readout

For each scalar reader find its greatest absolute error on the input
box. Sum those peaks and divide by the sum of dense peak magnitudes.
Maximizers may differ by reader. For the output projection, allow each
head an independent probability vector over the 49 tokens. Use the
headwise triangle bound with a distinct maximizing token per head.
This enlarged uncertainty set need not be reachable by the model.

For an external check use the same eight unlabelled probes and
checkpoint as the predecessor. Intervene in one block at a time,
leaving upstream inputs, scores and the rest of the network unchanged.
Use one input scale per image window. Compare errors on values,
projected attention and logits, and record top class changes against
dense and original outputs. These are descriptive controls. The exact
decision above uses only the integer operators. Preserve disagreeing
empirical rankings. Stop at this comparison.
