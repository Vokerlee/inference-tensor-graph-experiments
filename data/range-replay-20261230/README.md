# A capped range directory for an exact streaming decision

## Contract and prediction before execution

One lane receives 65,536 unsigned 12-bit values, one per tick.
The analytical projection uses a balanced row of plus and minus
ones. Let P be its signed sum, D the sum of absolute deviations
from the actual mean. The required result is the bit for 2P > D + 1.
No intermediate rounding or division is necessary.

A lane has 5,120 retained bits, one private 16-bit scratch port
with one word per tick, independent addresses across lanes and
no free trace of past arrivals. Simultaneous local register updates
are assumed. Test whether a 64-way directory with a limit of 32,768
entries per band and a single overflow histogram makes an exact
decision within 78,208 model ticks. The limit includes the input,
12,288 replay words and 384 setup and control ticks. Every store
during acquisition is charged to that tick. Reserve 76 pages of
2,048 words per lane. Charge the packing fragment and all pointers.

The competing explanation is that ordinary packing, unbounded
range logs or two moments already make replay unnecessary.
The direct comparison grants each fixed range an explicit count
and offset sum, optional extrema, and a dense low-bit stream.
A pair of opposite decisions must agree on those summaries.
Compare a packed 12-bit scan as well. This is a named control
class, not an unrestricted firmware optimum.

## Failure conditions

- Any discrepancy with the independent positive-part oracle, with or
  without the optional screen, invalidates the handler.
- Reject any duplicate write, pointer overflow, fragment or counter
  overflow, more than three decodes per replay word or excess replay.
- Charge the same output obligation in all designs. Do not infer a
  clock frequency or a model speedup from this stream experiment.
- Validate a full-page crossing, overflow at one entry past the cap,
  single-code concentration and reversals one integer unit from the
  threshold. Use deterministic inputs, without fitting to a trace.

## Equal-capacity challenge

A fixed first page per band reserves more than three times the raw
tensor capacity. Replace these pages and the local link array by
a pool of 256 pages of 128 words. Each page starts with its eight-bit
predecessor and holds exactly 340 records. Predict at most 5,112 retained
bits, 8 MiB of scratch over 128 lanes and 78,256 ticks. A first page
containing only its first record must work without any actual word.
Check all positions up to the cap, the allocation limit and the same
two opposite decisions as above. Reject any discrepancy or extra store.
