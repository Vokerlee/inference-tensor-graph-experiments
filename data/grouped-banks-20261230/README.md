# Which trained banks can identify the response at fixed weights?

## Frozen question and predictions

A filter per output channel has nine spatial entries per input
channel. For 128 output channels, a necessary dimension condition
for full column rank on a group of c inputs with k known banks is
9c ≤ 128k. Rank over the rationals is sufficient for a linear
right inverse on output tests. The practical question is whether
the input program has to be universal over arbitrary weights.

1. For each of the ten archived signed four-bit banks, every group
   of 14 consecutive input channels in cyclic order has rank 126.
   Test all 1,280 groups. This certifies any subinterval. A group
   of 15 cannot have rank 135 on one bank.
2. With the same input fields and decoder across banks, any nine
   out of ten should have joint rank 1,152 over all channels.
   Test all ten omissions. Eight banks supply at most 1,024 rows.
   This checks reuse of one input program across layers. No fusion
   or simultaneous execution of these layers is assumed.

Use exact elimination with two fixed integer moduli, trying the
second only on failure of full rank. A successful minor certifies
the rational rank. Failure for both moduli is inconclusive unless
there is an independent dependence witness. Do not change the
banks, the group ordering or the prediction after seeing the results.
A deliberately dependent matrix checks rejection. Collect the
lower ranks and all uncertified cases, then stop.

## Evidence scope

Use the [frozen SDXL and SD 1.5 cohorts](../../reports/statistics/2026-12-27-dense-operands/README.md)
and their pinned header, tensor and integer code digests. Both
cohorts are known. Group rank and shared activation access are
the new tests. The grouping is a program restriction, not a
claim about the implementation of the pretrained models.

[Conditioned reader](../../reports/statistics/2026-12-30-conditioned-image/README.md)
and [individual channel comparison](../../reports/statistics/2026-12-30-tolerant-rank/README.md)
motivate the comparison. A final byte can saturate. For the new
test vary at most 22 fine scalars in a target window. Put one
marker channel at each outside site to force step four or eight
in windows extending outside the target. For a three by three
output, at most nine marker entries have magnitude 48 after
restoring the step. The other active entries have restored
magnitude at most eight. Hence the preconditioning magnitude
is bounded by 7 × (9 × 48 + 22 × 8) = 4,256. Varying a signed
bias byte visits exactly two consecutive half ties. Their
rounding directions are opposite and neither code saturates. The verifier checks the entire integer interval.
This is a property of the specified receiver, not an accuracy
test on images.
