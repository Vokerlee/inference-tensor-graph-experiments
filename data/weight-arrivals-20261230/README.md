# Control for cold population of the local weight store

Keep the [conditioned image trace](../../reports/statistics/2026-12-30-conditioned-image/README.md)
and all ordered input words and matrix weight injections. Keep the 128
reserved startup ticks and one conditioning read. The new comparison is
a worst-case 152,960 issues. This is the count for the ten-return
[single-strip program](../../reports/statistics/2026-12-30-local-strip/README.md)
or an 18-return pair of equal-step vertical neighbors up to two rows
apart. In the two-label regime the worst column of length 256 permits
85 pairs. Every three consecutive labels allow a pair. Alternating
runs of three attain the bound up to the two singleton boundaries
(truncate after 256 positions). See the archive for the older
fixed-program threshold. The new threshold is external to this replay.

## Predictions and rejection rule

- The first local weight read occurs 2,250 ticks after raw intake.
  Of these ticks 1,488 can serve weights after retaining raw words.
  The original 512-word allowance suffices with one access per tick.
- With all 2,304 words materialized and no forwarding, a single bank
  misses the deadline. A second independently accessible bank of
  213 words exactly ties it. Redistributing one further word into
  that bank beats it. At 408 words no extra preload delay remains.
- A single store with immediate forwarding can also meet the budget.
  Two independently addressed half-width stores can omit the third
  pair in each point and beat it without simultaneous reads and fills.
  If either succeeds, a new weight arithmetic unit is unnecessary
  for this deadline.
- Reject any schedule with one wrong input or weight word, an access
  conflict, memory overrun, lost startup tick or nonpositive claimed
  margin. Check the original vertical labels as a negative control.
  Verify that a forced two-step image reaches the new comparison
  count and that all-horizontal pairing remains valid. Do not infer
  device latency, a lower bound against other kernels, or model quality.
