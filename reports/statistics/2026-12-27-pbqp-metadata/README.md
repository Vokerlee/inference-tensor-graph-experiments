# Reallocating scale redundancy to selected four-bit weights

[Choices at nine kernel positions](../2026-12-27-pbqp-taps/README.md) ·
[Grid condition](../2026-12-27-pbqp-grid/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

At 524,108 bytes, moving bits from the scale representation to
selected coefficients improved TAEF1 previews on 82 previously
unused generated inputs. Mean image error fell 7.08% compared with
the all-three-bit magnitude budget. Using the full pairwise cost
instead of the sum of single-change costs lowered error by 8.36%.
The difference to the previous two-dictionary method was 1.89%
with an interval crossing zero. We cannot rank these two variants
reliably from this comparison.

## Where the bits come from

Each of the 33 inner convolutions has 64 output channels. At one
kernel position in a channel, called a tap, 64 input weights use 16
twelve-bit indices into the magnitude-budget dictionary. Each tap
has its own positive binary16 step. For each channel the existing
portable grid restricts all nine steps to integer multiples from
1 through 7 of a common binary16 base.

Express each step as an integer number of units of 2⁻²⁴.
Take the gcd of these nine integers to obtain a common step. The
quotients are at most seven because the original base divides the gcd.
The gcd fits in binary16. Its odd part divides the odd part of each
step and it is no larger than the smallest step. We also check the
binary16 round trip. Store each multiplier in three bits. A fourth
bit selects either the existing three-bit average or 64 signed
four-bit integers in [−8, 7]. The largest integer sent to the
convolution is at most 7 × 8 = 56.

| One layer | Original bytes | Reallocated bytes |
|---|---:|---:|
| Scale information | 64 × 9 × 2 = 1,152 | 64 × 2 + 576 / 2 = 416 |
| Weight data before upgrades | 13,824 | 13,824 |
| Upgrade allowance | 0 | 736 |
| Total | 14,976 | 14,976 |

A four-bit tap costs 32 bytes instead of 24. Up to 92 taps per
layer can therefore be upgraded. The file stores the two streams
in row order and pads unspent bytes with zeros. No list of tap
identifiers is needed. The two boundary layers, biases, checksum
and file length stay unchanged.

## Cost and scope of the exact solution

Start with the three-bit proposal in each channel. For every tap
try all seven multipliers, starting from the nearest signed
four-bit weights at that step. Sweep the 64 coordinates once in
each direction, minimizing the one-coordinate quadratic with
other taps held fixed. Offer the best of these seven vectors as a
replacement. These candidates are heuristic.

With H the normalized patch Gram matrix, f the half gradient at
the original row and dᵢ a replacement padded by zeros outside its
tap, the unary cost is 2 dᵢᵀf + dᵢᵀH dᵢ. Two accepted changes
also contribute 2 dᵢᵀH dⱼ. This follows by expanding the squared
residual as in the [switching experiment](../2026-12-27-pbqp-taps/README.md).
For a channel r, score all 512 patterns and keep the minimum Fᵣ(k)
for each number k of selected taps. Combine channels by the recurrence

    D₀(b) = 0
    Dᵣ(b) = min over 0 ≤ k ≤ min(b,9) of Dᵣ₋₁(b−k) + Fᵣ(k).

Dᵣ(b) is the smallest change for r channels with at most b upgrades.
The cost separates by channel and k determines the complete resource
effect of a row. This proves exactness for the fixed candidates and
layer inputs. The empty plan remains feasible. We check all capacities
against a reverse recurrence with exact rather than upper-bounded
counts, then compare the selected loss with direct FP64 convolution.
The result does not optimize future nonlinear layers jointly.

Weight ranking takes favorable changes by squared weight error.
Additive ranking takes the most favorable unary costs. Both stop at
the same limit of 92. Each strategy fits its own downstream layers.
At the inputs reached by joint selection we also score the alternatives
on exactly the same proposals and inputs. Additive choices raise the
actual layer loss over the starting row collection in 31 of 33 layers.
For example, in the 32nd inner convolution the baseline sum over
channels is 2.6292. Independent decisions add 3.3989, whereas joint
allocation subtracts 0.0908 with 12 upgrades. These are local losses,
not image errors. Several proposals can compensate for the same
residual, so their separate gains cannot simply be added.

Joint selection uses 1,275 of 3,036 available upgrades. Only three
layers fill the allocation. Counts per channel for zero through four
upgrades are 1,050, 885, 145, 28 and 4. None uses more than four.
The nine position totals in raster order are 133, 104, 166, 101,
74, 101, 120, 126 and 350. Spatial role and the order of feedback
are confounded. This alone cannot justify hardwiring a position.

## Previously unused generated images

Exclude the eight pilot records and the earlier 64 and 96 scored
records from the 250-record shard. Score all remaining 82. No scored
item shares an index, ID, image hash or latent hash with either
earlier scored set. All five common compressed files have identical
hashes to the preceding 96-input test. The task is still restricted
to one generator and shard. All fits used only eight OpenCV photos.

MSE columns are multiplied by one million. The references are
published RGB and uncompressed TAEF1 on the same latent. SSIM uses
published RGB. Median time on four EPYC 7763 CPU threads covers
one 512 × 512 decode with resident parameters.

| Plan | Image MSE | FP32 MSE | SSIM | Median ms |
|---|---:|---:|---:|---:|
| Original FP32 | 1002.4 | 0 | .91839 | 924.09 |
| Dense three-bit | 2543.0 | 2624.2 | .85650 | 666.94 |
| Two slots | 1906.1 | 1834.5 | .84755 | 669.80 |
| Mixed | 1538.3 | 1393.6 | .87521 | 669.26 |
| Magnitude budget | 1484.6 | 1334.2 | .87871 | 670.11 |
| Two dictionaries, joint | 1406.1 | 1238.2 | .88769 | 669.40 |
| Upgrade by weight | 1534.0 | 1385.2 | .87267 | 668.40 |
| Upgrade by unary cost | 1505.4 | 1363.1 | .88216 | 667.49 |
| Upgrade jointly | 1379.5 | 1221.0 | .88886 | 665.02 |

Reduction is one minus the ratio of mean image errors for joint
upgrades and each comparator. Paired 95% bootstrap intervals describe
variation over images. Saved and lost sum positive and negative
per-image improvements separately, in millionths.

| Comparator | Reduction % [interval] | Wins of 82 | Saved | Lost |
|---|---:|---:|---:|---:|
| Dense | 45.75 [41.21, 50.40] | 80 | 95,700 | 295 |
| Two slots | 27.63 [25.19, 30.25] | 82 | 43,181 | 0 |
| Mixed | 10.32 [7.80, 13.19] | 75 | 13,720 | 698 |
| Magnitude budget | 7.08 [5.21, 9.24] | 73 | 9,240 | 625 |
| Two dictionaries | 1.89 [−0.18, 4.11] | 55 | 5,103 | 2,919 |
| Weight ranking | 10.07 [7.65, 12.93] | 76 | 13,148 | 476 |
| Unary ranking | 8.36 [6.20, 10.77] | 68 | 11,271 | 945 |

The joint fit took 18.6 seconds summed over the 33 layer calls,
including checks and subprocesses. Of that, 1.93 seconds generated
upgrades and 0.58 seconds covered the three planning rules and their
checks together. These single observations cannot establish a timing
advantage. All plans expand to dense bytes for execution.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52145989238) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/9913b3d78d992580c19913110d4f3d400b955457/.github/workflows/pavt-flux.yml)
with budget enabled · [Planner](../../../scripts/pbqp_budget_search.py) ·
[Packing](../../../scripts/pbqp_budget_codec.py) · [Checks](../../../scripts/pbqp_budget_check.py) ·
[Inputs](inputs.json) · [Fits](fits.json) · [Scores](test.json) · [CPU](cpu.txt).
