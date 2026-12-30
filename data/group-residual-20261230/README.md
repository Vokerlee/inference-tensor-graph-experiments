# Can grouped residual sums replace one bit of activation precision?

Use the [same frozen matrices](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/1a5ead47152f90e64d756556d02c3ec5641918f0/reports/statistics/2026-12-30-row-balance/README.md)
and all 768 rows of each of the six 256-input projections.
No new model or image selection. Change the hardware information
contract, keeping the four-bit midpoint error as the reference.

## Prediction

Predict that **every block** needs at least 55 channels in singleton
groups. This suffices to rule out replacing a 256-channel A4 prefix
by an A3 prefix plus a separate 256-bit field of exact group sums.
Test all six cases even after a failure. A failed bound leaves the
decision open. The prediction concerns a fixed partition shared by
all rows of a matrix. Each block can use a different partition.

## Interface

The fine activation has 256 odd levels from −255 to 255. Its source
is mean centered and scaled to this peak before rounding. This is
a hypothetical input to the trained matrix. It need not describe the
checkpoint's actual normalization or the distribution of its inputs.
For a row w the four-bit midpoint maximum is 15 times its absolute
weight sum, in doubled units. Keep this bound for every output.

The three-bit code discards a residual of radius 31. Side information
may depend on labeled prefixes but may not distinguish permutations
of residuals within a group. For the packet claim, require that all
group residual sums be delivered exactly in addition to the prefix.
The error bound allows entire residual histograms for free.

## Test

For nonnegative row prices y let D(i,k) be the sum over rows of y
times the absolute distance of coefficients i and k. Find nonnegative
channel prices v satisfying v(i)+v(k) <= D(i,k) on all distinct
pairs. Any partition with at most 54 singleton channels must satisfy

    31 * sum(202 smallest v) <= 15 * sum(y times absolute row sums).

This follows by bounding a group's sum of pair distances by its size
minus one times the sum of absolute deviations from a median. For a
fixed partition, opposite residuals on pairs of high and low weights
attain that deviation while preserving each residual histogram.

The first candidate prices use uniform row weights and half the nearest
column distance per channel. If needed, use a bounded linear program
to improve the witness. Verify the final result over every pair in
integer arithmetic, independently of numerical optimality. Report the
strongest singleton requirement among the checked candidates.

The 55-group ceiling follows by pinning two opposite peaks with fixed
prefixes. For k groups at least 32^(k−2)/7875 different sum tuples
can occur at the same prefixes. For k >= 56 this exceeds 2^256.
Any partition into 55 or fewer groups on 256 channels has at most
54 singleton channels. This argument does not price lossy side
fields, residual addresses, overlapping measurements or changing
the partition with the input.
