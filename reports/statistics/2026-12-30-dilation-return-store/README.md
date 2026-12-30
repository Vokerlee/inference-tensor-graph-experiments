# Live returns, shared arithmetic and the order of destination visits

[Predictions](../../../data/dilation-return-store-20261230/README.md) ·
[Checker](../../../scripts/dilation_return_store.py) ·
[Recorded results](dilation-return-store.json) ·
[Parent layer comparison](../2026-12-30-shared-dilation/README.md)

## Decision

The saved product count alone does not determine storage. With free
site order, one live return suffices to save 3,528 issues on 72 by
72. A second allows another 72. That last step also adds 360
intersite returns. A price above one fifth of an issue per transferred
return removes the benefit of the second slot in the additive model.

### Contract

Use shared 3 by 3 filters at rates d, 2d and 3d with zero padding
on a square of side 12d. Fix all inputs and outputs across plans.
Each site vector has step 4 up to peak 28 and 8 above, signed codes
clipped at magnitude six and rounded to nearest with ties to even.
A five-bit activation field holds (step / 4) times the code and
all sums have the same gain 4. Every schedule uses these same fields,
including the independent reference. The parent used window steps.
Its byte outputs are not the reference for this new contract.

An issue holds two vectors of products. Pair odd requests in distinct
branches only when their physical input and filter offset coincide.
Compute the common tap at the earlier site. One intersite pair occupies
one return slot until its later site. Consume incoming returns before
opening new ones. Finish each site in one visit. Current site
accumulators are separate. Unpaired positions use direct products.

## Recorded comparisons

| Side | Order | Issues | Issues saved | Intersite returns | Peak live |
|---:|---|---:|---:|---:|---:|
| 12 | independent | 1,640 | 0 | 0 | 0 |
| 12 | free | 1,576 | 64 | 0 | 0 |
| 12 | free | 1,548 | 92 | 28 | 1 |
| 12 | free | 1,542 | 98 | 46 | 1 |
| 12 | free | 1,540 | 100 | 56 | 2 |
| 12 | original raster placement | 1,540 | 100 | 80 | 13 |
| 72 | independent | 59,040 | 0 | 0 | 0 |
| 72 | free | 56,736 | 2,304 | 0 | 0 |
| 72 | free | 55,728 | 3,312 | 1,008 | 1 |
| 72 | free | 55,512 | 3,528 | 1,656 | 1 |
| 72 | free | 55,440 | 3,600 | 2,016 | 2 |
| 72 | original raster placement | 55,440 | 3,600 | 2,880 | 438 |

All raw integer responses matched the reference before final rounding.
The replay uses four input channels, one output filter, seed 3185 and
one independent phase for side 12 or all 36 phases for side 72.
Each phase gives 200 odd requests and 1,224 admissible pairs.
For P pairs and S intersite returns the checker verifies the local
inequalities underlying 3P − S ≤ 248 and 5P − S ≤ 444 on every
edge. The bonus for a local pair can be used once per site because
only three branches exist. These certificates and the two elementary
bounds P ≤ 100 and P − S ≤ 64 price the free-order strategies.

### Limits

The raster placement reuses the parent assignment. It attains the
minimum peak for full pairing in that order. Its transfer count is
a measured count, without a claim of optimality. Different mappings
and orders can trade partial outputs for product storage. Access to
all inputs and scatter of completed sites are free here. No elapsed
time, physical bandwidth, total SRAM or network accuracy is implied.

## Reproduction

Run `python3 -B scripts/dilation_return_store.py` from the repository
root at [8c48558a1dc3](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/8c48558a1dc3e00f8448a365dd6f7f766206b9a2)
using CPython 3.12.16 and assertions. The [hosted job](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52798805592)
uses only the standard library. The output `dilation-return-store.json`
has SHA-256 `730242db28f28772fd89e39adf7fadc37b19c075d09e7eadc5774aa4fe54fa42`.
