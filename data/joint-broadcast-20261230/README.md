# Common lane assignments at the subpixel output

## Decision before replay

Use the [archived integer operator](../../reports/statistics/2026-12-30-swin2sr-broadcast/README.md)
unchanged. Its first two exclusions depend on native panels or complete
pairs. The third, unrestricted schedule did not yield an exclusion under
independent channel prices. The unresolved comparison has 256 readers,
128 scalar lanes, two issues per valid position and 256 activation slots.
A reader may receive any number of lanes in an issue. The assignment has
to be the same across all 64 input channels.

Predict that enforcing a common assignment rules out **every** schedule
at this budget for the exact sums. No new input images, layer choices or
weight conversions. Keep the third comparison open if the computed lower
bound fails to exceed 256. Do not select a different coloring or change
the contract after the result.

## Check

1. Allow up to 320 slots, a relaxation of the target. For each reader,
   divide 320 by its number of active channels and round down for a
   multiplicity cap. In each active channel rank must cover multiplicity.
2. Set thresholds 0 through 3. Use distinct primitive binary factor weights
   as in the original record. For compatibility only, round down the
   weights to thousandths. Each channel of rank at most t can spend
   10 (2^t − 1) on the sum of weights times (2^multiplicity − 1).
   For singles and pairs minimize this charge over one shared assignment
   by the 128 cheapest allowed increments. Use a heap to cross-check
   each sorted minimum.
3. Keep possible singles as vertices and possible pairs as edges.
   An actual set at or below t must be a clique. Use one deterministic
   saturation-degree coloring, ties by degree then smaller channel ID.
   Verify the proper coloring directly. No optimal coloring needed.
4. Upper bound the linear demand at integer rank r by the line through
   (4,150) and (6,512), adding step corrections at ranks below four.
   Charge each correction to the corresponding color count. The sum
   over the schedule must cover the exact unrounded total distinct degree
   per position. Limit the resulting unconditional width bound to 321,
   since larger widths were outside the relaxation.

This tests a necessary condition at full use of the return lanes. It
does not measure extra issues, image quality, execution time or energy.
