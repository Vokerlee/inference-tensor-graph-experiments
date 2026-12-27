# Selecting one weight dictionary per channel or per tap

[Alphabet control](../2026-12-27-pbqp-alphabet/README.md) ·
[Application summary](../2026-12-27-pbqp-applications/README.md) ·
[Integer expansion](../2026-12-27-pbqp-grid/README.md)

## Result

On 96 previously unused generated inputs, a joint choice across nine
kernel positions lowered average published-image MSE by 5.92% against
the strongest fixed dictionary and 2.42% against independent switches.
The estimated gain over a single choice per output channel was only
1.10% and its interval included zero. All compressed files occupied
524,108 bytes. Use channel selection if fitting time matters and
the smaller change in fidelity is acceptable.

## A switch without another metadata field

For every output channel of each inner convolution, nine spatial
offsets each carry 64 coefficients. A tap denotes the 64 entries
at one such offset. Compare the mixed dictionary and the integer
ball with sum of absolute values at most eight. Each tap has 16
twelve-bit indices and a strictly positive binary16 step. The new
reader uses the sign bit of this step for the dictionary and its
absolute value for reconstruction. A new file tag distinguishes
this convention. Each file expands to the same oneDNN interface.

A step grid belongs to a whole output channel. Splicing independently
fitted taps could prevent expansion to integer bytes. Instead fit two
candidate grids, one with each dictionary as anchor. Within a grid,
compute two proposals at exactly the same nine steps, one complete
feedback pass for each dictionary. For a given tap keep the other
proposal only if its integer entries still fit in magnitude 63 when
multiplied by the tap's scale multiplier. Obtain the multipliers by
dividing the integer step ticks by their row gcd. The anchor is
always feasible. Check the final reconstruction and all 2,112
integer rows before measuring the deployed decoder.

## Projecting the quadratic

For one row let Y be the rounded calibration patches, t the target
and P the patch count. Write H = YᵀY/P and f = Hw − Yᵀt/P for
the anchor weights w. Let dᵢ be the replacement minus the anchor
at tap i, zero elsewhere. For binary switches xᵢ the exact change in
the layer reconstruction objective is

    Σᵢ (2 dᵢᵀf + dᵢᵀH dᵢ) xᵢ + 2 Σᵢ<ⱼ (dᵢᵀH dⱼ) xᵢ xⱼ .

This follows by substituting w + Σᵢ dᵢ xᵢ in the mean squared residual.
The nine-variable PBQP has 512 patterns per grid. It optimizes over
the two proposed vectors for each tap, not all possible weight vectors.
We compare three selectors.

- **Row** chooses the better of the two anchor rows.
- **Separate** accepts every feasible negative unary change on a grid.
  Score their union with the exact objective and fall back to that
  anchor if necessary. Then choose the better grid.
- **Joint** scores all patterns and takes the best feasible combination
  across both grids. Directly rescore all 512 patterns of the first
  row per layer and grid in the original quadratic. Compare every
  selected row with the actual FP64 convolution.

Both switch methods start from the same model and fitting rules.
Changes propagate into subsequent calibration layers. Along the joint
trajectory, holding each layer's inputs fixed, 911 of 2,112 rows strictly
improved over separate switches by more than 10⁻¹². In 592 rows the
chosen taps use both dictionaries. Overall, 12,812 of 19,008 tap tags
select the magnitude budget. This establishes that the decision is used.
The decoder measurement below tests whether these local choices transfer.

## Previously unused generated samples

Freeze the files on the same eight OpenCV images. From the 250-record
first shard remove the eight pilot records and 64 scored in the
[initial comparison](../2026-12-27-pbqp-generated/README.md).
Take 96 equally spaced indices from the remaining sorted records.
The previous 64 and these 96 share no index, ID, latent hash or
image hash. This is a new subset of the same generator and shard.
The four fixed files have identical hashes to their counterparts
in the alphabet test. Both runs used EPYC 7763 hosts.

MSE columns are multiplied by one million. The references are the
published image and uncompressed TAEF1 on the same latent input.
SSIM uses the published image. Time is the median across 96 decodes
per method, with four CPU threads and shuffled method order. The
last column sums single-run fitting times for the 33 internal layers,
including checks and child processes but excluding network setup,
inter-layer execution and final file assembly. It indicates cost scale
only. The fitting and decoding times have different units.

| File | Image MSE | FP32 MSE | SSIM | Decode ms | Fit layers s |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 1189.0 | 0.0 | 0.91239 | 926.32 | — |
| Dense | 3204.4 | 3292.3 | 0.83640 | 671.20 | 16.2 |
| Two slots | 2138.2 | 2060.2 | 0.83155 | 666.23 | 17.2 |
| Mixed | 1723.0 | 1574.7 | 0.86213 | 671.89 | 16.9 |
| Magnitude budget | 1677.6 | 1515.7 | 0.86691 | 667.16 | 17.9 |
| Row | 1595.8 | 1431.8 | 0.87274 | 667.96 | 20.5 |
| Separate | 1617.5 | 1456.0 | 0.87333 | 669.34 | 23.7 |
| Joint | 1578.3 | 1390.4 | 0.87686 | 670.37 | 24.3 |

For the joint selector, reduction equals one minus the ratio of
mean published-image MSE. Paired 95% bootstrap intervals describe
variation over these images. Saved and lost sum positive and negative
per-image improvements separately, in millionths. The original FP32
decoder still has lower average error.

| Control | Reduction % [interval] | Wins of 96 | Saved | Lost |
|---|---:|---:|---:|---:|
| Dense | 50.75 [42.26, 58.62] | 96 | 156,110 | 0 |
| Two slots | 26.19 [24.18, 28.37] | 96 | 53,751 | 0 |
| Mixed | 8.40 [6.78, 10.17] | 83 | 14,487 | 592 |
| Magnitude budget | 5.92 [4.03, 7.97] | 82 | 10,861 | 1,327 |
| Row | 1.10 [−0.77, 2.71] | 57 | 5,348 | 3,668 |
| Separate | 2.42 [0.82, 4.25] | 60 | 5,823 | 2,060 |

Only the separate-switch comparison isolates joint selection using
the same two dictionaries and proposals. The larger differences to
fixed formats include the change of admissible choices. These data
support better mean fidelity at fixed file length. They do not show
a speedup at inference or guarantee better quality on every input.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52144034067) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/144dbae398dc8abaab485a47a108906a51e43560/.github/workflows/pavt-flux.yml)
with transfer enabled · [Planner](../../../scripts/pbqp_tap_search.py) ·
[Reader](../../../scripts/pbqp_quartet_codec.py) · [Fits](fits.json) ·
[Input identifiers](inputs.json) · [Paired outputs](test.json) · [CPU](cpu.txt).
