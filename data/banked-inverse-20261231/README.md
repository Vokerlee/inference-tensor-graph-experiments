# A narrow private port for a reordered spatial inverse

[Prior replay](../../reports/statistics/2026-12-31-interval-return/README.md) ·
[Checker](../../scripts/verify_banked_inverse.py)

## Frozen predictions

Hold the original archived W4 bank, designed input, upstream calendar,
17+15 packing, scale rule, 256-byte link and direct reference fixed.
Assign three locations to two private banks per parity. Each stores
one vector of 128 residues per address. Turn off unused accesses
in every program. No relay via the sink or a hidden state register.

* The five-word inverse needs all three pairs of locations. No
  static assignment to two banks can serve them. Exchange the
  locations of updated words according to the next event. Predict
  an eight-event repeating placement with no copy operation.
* Reconstruct all direct integer results and all 8,388,608 bytes
  using the physical locations, first for the existing eight-word
  path, then for seven and five. Both new programs should fit
  at most 512 bytes per direction per tick and finish in 134,853
  modeled ticks with ten stages to update the scratch.
* Retaining three vectors should reduce result writes by 3/8 from
  eight and total reserved return memory by 160 KiB. It should
  **increase** the sum of gated scratch traffic and result traffic
  from 36 to 38 vectors per tile. The seven-word update uses two
  registers and is expected to need 40. Count scratch and result
  reads and writes in both directions. No assumption of equal costs.
* Merge the parity banks and try a gather one tick earlier in
  separate negative controls. Each must fail. A failure at ordinary
  timing, changes to the archive, or a reference mismatch refutes
  the corresponding prediction. No inference about trained accuracy,
  silicon timing or optimality for correlated products.
