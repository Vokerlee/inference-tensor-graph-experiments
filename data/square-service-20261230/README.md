# A cold service test for the fixed 17+15 split

[Range witnesses](../../reports/statistics/2026-12-30-square-return/README.md) ·
[Prior strip timing](../../reports/statistics/2026-12-30-weight-arrivals/README.md) ·
[Graph](../../reports/statistics/2026-12-30-conditioned-image/README.md)

## Frozen checks

Use the ten frozen banks for range admission. Numerically replay the
bank setting the signed peak ceiling of six (transfer, unit 0, conv2)
on one designed 258 by 258 input with 128 signed integer channels.
Select the first step in 1, 2, 4, 8 with P ≤ 7 times the step for
each four-by-four input square. Round to nearest even and clip to
±6. The conditioning byte, scale restoration, final divide by 128,
rounding and clipping match the prior graph. The output tile changes.
Require exact equality against a direct convolution on the **same**
coded squares. Different scale partitions need not match.

1. With 256 byte activations per issue and a serial reduction plus
   midpoint shift, predict 131072 issues, 33282 distinct raw fetches,
   each fetched once, and 134715 cold model ticks through the final
   write. Require no collisions or overwritten data in the shared
   two-row store, argument and result transposes or scale memory.
2. Compare with the fastest archived cold strip schedule, and also
   with a strip path paying just nine issues per four sites. For
   identical square coding, compare with the separately justified
   lower bound of strictly more than nine ordinary local issues on
   average for the specified fixed linear decoder classes.
3. The direction must reverse if a single result bank can write
   only 384 bytes per tick and the new path still stores full words.
   Also report the reversal from a halved intake converter on the
   fixed trace. Do not infer either lower bound for recoded streams.
4. Force a missing signed carry correction and an illegal early
   role change. Each must be detected. No refit on the test input.

Charge a cold preload, two alternating weight contexts, activation
comparison and conversion, four vector add lanes at each transform,
bank transpositions, byte output and pipeline fill and drain.
Local RAM allowances are two independent 2 MiB stores. The shared
store is 64 MiB with a separate output write stream. The operator
comparison fixes the modeled clock and bandwidth. This is neither
a device benchmark nor an image quality test. The complete input
is generated from a fixed seed in the checker.
