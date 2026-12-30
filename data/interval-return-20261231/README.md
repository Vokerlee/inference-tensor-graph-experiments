# Moving part of the spatial inverse ahead of a narrow return

[Original square](../../reports/statistics/2026-12-30-square-service/README.md) ·
[Fixed product ranges](../../reports/statistics/2026-12-30-square-return/README.md)

## Frozen predictions

Hold the square, taps, local scale rule, arithmetic, input, and byte
receiver fixed. This is a new execution test on the old capture.
The original schedule sends both products in full. At 256 bytes
per tick this needs at least 262,144 ticks to write its results.
The issue floor of a nine-issue strip is 147,456 ticks.

1. The ten frozen integer banks fit the centered lift modulo 65535
   at activation peak six. On the full designed input of the archived
   transfer bank, centered lifting must reproduce the direct integer
   convolution and every final byte. Replacing the cyclic rotations
   by ordinary shifts should fail. No bank selection after replay.
2. Keep the eight panel pairs. Process corners clockwise, each followed
   by the next edge. The first and last two panel spaces intersect.
   For independent residue pairs this reduces sender memory from four
   to two 16-bit words per tile and column at one word of service.
   Check the span argument over all four prime factors. The lower
   bound does not apply to reachable products of the trained bank.
3. Two single-port parity banks with 64 KiB total state, eight extra
   pipeline ticks and a one-panel delay should give 134,851 ticks
   including output. A write and read to the same scratch bank in
   one tick, a missed scale tag, an early drain or a wrong output
   invalidates the program. Try both one fewer parity bank and one
   earlier gather as negative controls.
4. Also test a full inverse before storage with four words of state,
   ten extra pipeline ticks and a burst of four result panels. With
   more local bandwidth it should also beat the strip issue floor.
   Compare which resources are actually necessary. A single shared
   scratch access per tick for the fixed dense update or a converter
   of 128 entries per tick should eliminate the gain.

Keep all earlier upstream assumptions. The two designs have distinct
scratch bandwidths. A fixed depth is an architectural assumption, not
a measured circuit. No prediction of model accuracy, hardware clock,
device energy, or a universal lower bound over other decompositions.
