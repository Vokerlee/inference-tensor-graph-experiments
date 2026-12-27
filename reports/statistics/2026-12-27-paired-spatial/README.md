# A fixed row choice removes the carry store on five layers

[Predictions](https://github.com/Vokerlee/tensor-inference-experiments/blob/da7b08479fed2b166709aa7b132869b5e6352228/data/paired-spatial-20261227/README.md) ·
[Paired inverse](../../../scripts/paired_inverse.py) ·
[Checks](../../../scripts/verify_paired_inverse.py) ·
[Trace](../../../scripts/paired_spatial_path.py) ·
[Arithmetic data](paired-inverse.json) · [Service data](paired-path.json)

The [earlier test](../2026-12-27-winograd-carry/README.md)
preserved the direct spatial answer by adjusting four product
bits. Here a pair of reductions is available before the return.
The producer can itself do the first inverse on that pair.
The trained cohort and its quantizers are unchanged. This tests
the interface using the same evidence, without model inference.

## What must remain live?

For each middle row compute half the sum and half the difference
of the two interior products. For either resulting column the two
integers r,s have equal parity. The consumer needs their half sum
and half difference modulo 65536. A producer with two 18-bit
modular accumulators emits the low word of r and retains bit 16.
It omits bit zero from s and flips the top transmitted bit by the
retained bit. The other column uses a second retained bit.

If s fits a signed 16-bit word for every patch, just transmit s
and the shifted r. Restore the missing parity of r from s.
Edges require one exact halving within a pair. Corners need no
division. The worst magnitude for either half result of middle
row i is twice the activation peak times the sum over channels
of max(|G[i,1]|, |G[i,2]|) for the transformed kernel G.
The two horizontal coefficients have magnitudes summing to
that maximum and both vertical positions can take matching
signs. Transposition tests the other first axis.

| Residual and convolution | Peak | Worst r | Worst s | Worst s after transpose | Unsafe first-row sign choices out of 128 |
|---|---:|---:|---:|---:|---:|
| 0.2 | 13 | 62036 | 23478 | 21944 | 21 |
| 1.1 | 15 | 52050 | 26490 | 30030 | 17 |
| 1.2 | 16 | 62112 | 21568 | 22432 | 42 |
| 2.1 | 16 | 48192 | 27680 | 26592 | 26 |
| 2.2 | 14 | 62104 | 19320 | 20216 | 41 |

Every filter passes with the same signed second row. Remove
the 8192-byte persistent store in this deployment. The other
choice has a witnessed mismatch at every reported unsafe
filter. All 2560 extreme-patch comparisons agree exactly
between direct convolution, the eleven-issue construction,
the folded bit and odd arithmetic. The chosen safe branch
also agrees. On a complete two-bit residue domain 1024
cases pass with folding, while assuming a signed first row
without the bound fails 768 times. These are engineered
inputs. The result does not imply a quality gain.

## From spatial bytes to spatial answers

The model starts with quantized complete patches including
duplicated halo and pretransformed weights in 64 MiB on die.
It ends at four 128-channel signed 16-bit vectors per patch.
No online scale search, weight transform, padding generator,
bias or nonlinear consumer is included. Two proposed 128 × 128
integer halves take 256 bytes per tick in total. The return is
128 pairs of 16 bits. Equal port widths do not imply equal area.

- Load 256 KiB once in 1024 ticks. While inputs stream, a
  separate 256-byte local read port loads a 32 KiB context in
  128 ticks. Alternate two contexts over eight 256-tile sweeps.
  Cell (i,j) uses a weight at issue+i+j. Row i of a replacement
  reaches column j at reload+i+j. The tightest reuse leaves
  one tick between last use and overwrite. The matrix latency
  allowance is 256 ticks including skew and alignment. The
  model assumes registered wavefronts and distinct weight wires.
- Each of 512 ring rows contains one byte per bank. Gather
  eight rows per patch, one read and one independent write per
  bank per tick. The two separable input stages each use two
  128-lane adds or subtracts per tick. Alternate two tile
  register sets per stage. Two row pairs of the interior,
  four edges and two corner pairs are the eight panel entries.
  Store in tile order, issue in pair order, then reverse the
  order on reading the result. Each of the two argument banks
  supports one 256-byte access per tick. Each of the two result
  banks supports one 512-byte access per tick.
- Pair arithmetic uses two 128-lane add/subtract operations,
  fixed shifts and optional state in one stage. The first
  two sweeps use a 32-byte state port in the generic variant.
  Collection gathers a whole tile. Reconstruct the four
  interior values in two ticks. Add the horizontal edges,
  vertical edges and signed corners in two ticks each.
  Deliver at 128 bytes per tick on a separate port. Register
  sets permit the operand reads and permutations for these
  operations. The checker counts stage occupancy, records
  and ports. It does not simulate their logic delays.
- Including 24 KiB of tile scratch, both contexts, full ring
  and optional state, arguments use 1540096 bytes of 2 MiB.
  Two result banks occupy all 2 MiB. The global objects total
  3407872 bytes. Array registers, skew lines, interconnect
  and arithmetic are separate hardware. The peak live record
  count is smaller than the two-bank allocation.

For four groups of 256 tiles, the first issue is at tick 3104
and the first output at 5425. The last delivery ends at 13617
exclusive. Both steady periods are 2048 ticks per group.
Cold completion is therefore materially longer than 8192 ticks.
A single ring access collides on 8184 ticks and imposes at
least 16 ticks per tile. A single shared global port collides
on 3791 ticks and needs at least 12 with this traffic.
One weight context collides on 3968 ticks under this reload
order. Removing an arithmetic lane from either input stage
or the inverse doubles its service demand. Conflict counts
invalidate this trace, without making it an optimal lower
bound over different mappings.

## Comparison and stopping boundary

Packed direct uses 18 issues for 4 × 9 × 128 terms.
One-axis F(2,3) uses at least 12 for 2 × 4 × 3 × 128
terms. The shared horizontal tap uses four vertical issues
per residual and three more on the common term. The eight
split issues are achieved end to end in steady state under
the declared resources. An early inverse uses the same
two directions. Odd arithmetic may match this issue count
with appropriate modular logic. The trace gives no timing
advantage of binary over odd arithmetic.

An unrestricted dense frame can defeat the independent
patch comparison. Even over reals an 8 × 8 input yields
6 × 6 outputs using 8 × 8 plane products by polynomial
evaluation, 64 ordinary issues with one direction each.
Nine separate split tiles take 72. This counterexample
allows unrestricted transformed widths and free transforms.
It is not a byte implementation. Reopen a frame comparison
only with a specified support, operand constraint and
complete competing schedule.

## Reproduction

From the repository root use Python 3.12.16 and the NumPy
pin in requirements.txt, one BLAS thread. Run
`python -B scripts/paired_spatial_path.py` and
`python -B scripts/verify_paired_inverse.py`.
Compare both JSON files exactly. The second command reads
only the pinned header and five filter ranges, checking all
digests against the earlier report. The trace requires no
network access. See the [hosted check](../../../.github/workflows/paired-spatial.yml).
