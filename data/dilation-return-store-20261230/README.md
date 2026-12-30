# Store, replay and destination order on shared filters

The [earlier replay](../../reports/statistics/2026-12-30-shared-dilation/README.md)
had different numerical outputs when a separate gain was used.
For this hardware decision fix one numerical contract for every
plan. Choose step 4 up to vector peak 28 and 8 above at each
input site. Feed the signed five-bit value (step / 4) times
its clipped code and apply the common gain 4. Weights stay
signed four-bit. Include the same unpaired local reference.

## Predictions before execution

For a square of side 12d the rates d, 2d and 3d decompose into
d² independent copies. Each issue handles two tap vectors.
One pair may share one physically identical tap with unchanged
filter offset. Count one live vector between visits to distinct
paired sites, with incoming values consumed before outgoing ones.
No partial destination can persist for free. Inputs are resident
and final outputs may be scattered when the order is free.

- Per copy, predict (saved issues, intersite transfers, peak live
  vectors in a free order) of (64, 0, 0), (92, 28, 1),
  (98, 46, 1), (100, 56, 2). Test the resource inequalities
  3P−S ≤ 248 and 5P−S ≤ 444 by checking every allowed edge
  with fixed local potentials, including the per-site bonus.
- The previous full assignment in raster order should need
  12d²+d live vectors. The same count is necessary for any
  full assignment by the early prefix of the first branch.
  Test d=1 and d=6 with full visit records and compare the free
  order on identical inputs. The previous assignment need not
  minimize transfers.
- Reject any nonidentical tap, unmatched or duplicate consumption,
  incorrect output, missed price boundary or excess live count.
  Check even tap counts at the borders and explicitly account
  for same-site pairs.

These are paid product returns, not minimum information in bits.
This test does not model a line buffer, a weight swap, memory
bandwidth or elapsed inference time. The estimates concern the
three shared-filter branches before normalization. They do not
measure segmentation quality or recover a trained checkpoint.
