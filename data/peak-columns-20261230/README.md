# Activation storage before a trained four-bit bank

## Prediction fixed before fetching weights

For both independent five-layer cohorts of the earlier dense operand
study, every choice of two last spatial sites should allow the
suffix to expose all 896 earlier signed column identities through
a final output byte. The prediction concerns all 360 bank and suffix
pairs, including the SD 1.5 transfer group. Do not select layers by
outcome or change the prefix length. Retain every exception.

The graph receives nine 128-channel vectors in a static, arbitrarily
chosen site order. Its only output at completion is a vector of 128
signed bytes. Finite binary16 activations use the largest magnitude M
in the entire patch. Round 7x/M to nearest with ties to even. For
M = 0 return zero codes. Use the existing per-row four-bit weight
codes. Add any fixed signed byte bias to an exact integer row sum.
Divide by 128, round with ties to even and clip to signed bytes.
This is a numerical contract over the operator domain. It is not
a claim about the deployed decoder or the distribution of its inputs.

## Tests

1. Confirm 1,536 distinct ordered activation magnitudes. Supply a
   binary16 peak from the suffix that maps each chosen magnitude
   to one and every smaller one to zero. Test availability of every
   suffix code. Perform integer comparisons on a common grid.
2. On each row let S be the sum of absolute suffix weights and v the
   sum of squares in the prefix. Keep all rows with at least two
   suffix unit weights, v > 0, u = S - 28 > 0 and u squared at least
   13v. This selection rule is fixed. Two units allow the peak and
   the remaining interval, and 28 codes of seven cover a shift of
   up to 192 integer units to the first positive output boundary.
3. On those rows check nonzero and distinct prefix columns up to
   sign. A failure invalidates the universal prediction even if
   a different certificate might work. Record the row counts and
   the exact address sets for failures.
4. If all pass, the count of distinguishable states exceeds a byte
   per scalar in the full patch. Compare against direct accumulation
   given the peak before the first read. Do not infer device cycles,
   accuracy, optimal memory with replay or a preferred spatial algorithm.
