# Is mixed support useful after controlling for the number of codes?

[Initial generated test](../2026-12-27-pbqp-generated/README.md) ·
[Search](../2026-12-27-pbqp-tree/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Expanding the two-position format from 1,350 to 3,750 labels
reduces the gap in published-image error. At 524,108 bytes the original
mixed code still reduces published-image MSE by 9.90% against that
stronger control. Allowing all four entries to share a magnitude
budget performs at least as well on average in this experiment.
The paired interval between the two flexible alternatives spans zero.
There is evidence against committing to two positions for every
group. These observations do not establish which flexible code
should be used everywhere.

## Matched alternatives

All methods use a 12-bit index per group of four adjacent input
channels, one binary16 step per tap and output channel, and the same
one-pass group feedback. They share the original eight calibration
photos, portable byte limit of 63, layer order, input rounding and
oneDNN path. The file includes the decoder parameters, header and
checksum. The code tables are defined by the reader.

| Code | Constraint on a group | Labels | Distinct vectors |
|---|---|---:|---:|
| Dense | Four entries from −4 to 3 | 4,096 | 4,096 |
| Two slots | At most two nonzeros of magnitude ≤7 | 1,350 | 1,233 |
| Wider two slots | At most two nonzeros of magnitude ≤12 | 3,750 | 3,553 |
| Mixed | Dense magnitudes ≤3 or the original two slots | 3,751 | 3,393 |
| Magnitude budget | Sum of four absolute values ≤8 | 3,649 | 3,649 |

For the two-slot encodings the labels choose two positions and two
values, including zero. With maximum magnitude m, distinct vectors
number 1 + 4(2m) + 6(2m)². For the magnitude budget, vectors with
j nonzero entries number C(4,j) 2^j C(8,j), by choosing positions,
signs and an ordered composition of a total no greater than eight.
This is the integer ball, including zero and all smaller totals.
We use its geometry as a control, without claiming the code family
itself as a contribution.

The nearest starting vector in the ball takes at most eight unit
increments. For step s, adding one unit at magnitude a with the
correct sign saves 2s(|w|−s(a+1/2)) in squared weight error. The
gains for each coordinate are decreasing. Taking the largest positive
remaining gain is therefore optimal for this initialization. The
subsequent triangular search accounts for interactions. Both new
initializers were checked by enumeration on 64 vectors each.
Each layer also checks four feedback decisions in its first row
against all labels, and verifies the loss by direct convolution.

The wider two-slot method tries 52 initial steps rather than 32,
so it can use all twelve magnitudes. The maximum multipliers on
the common integer grid are 15, 9, 5, 9 and 7 respectively.
The format comparison therefore includes the effect of fitting
the steps subject to these limits.

## Same 64 generated inputs, new host

We intentionally reuse all 64 scored inputs of the first comparison.
This is a stress test chosen after seeing those results. It provides
no new held-out sample. The files were fitted again on an AMD EPYC
7763. The four CPU threads process one 512 × 512 output at a time
in shuffled order. The first two numeric columns are mean squared
errors multiplied by one million. Smaller errors and higher SSIM
are better. The two references are the dataset RGB image and the
uncompressed TAEF1 output on the same latent.

| Code | Published RGB | FP32 | SSIM | Median ms |
|---|---:|---:|---:|---:|
| FP32 | 950.1 | 0 | 0.92127 | 919.93 |
| Dense | 3,174.2 | 3,183.8 | 0.84988 | 657.00 |
| Two slots | 2,037.3 | 1,911.7 | 0.84736 | 660.69 |
| Wider two slots | 1,779.3 | 1,628.6 | 0.85621 | 666.20 |
| Mixed | 1,603.1 | 1,420.6 | 0.86934 | 667.30 |
| Magnitude budget | 1,572.0 | 1,368.0 | 0.87775 | 659.38 |

Published-image error reduction is one minus the ratio of mean
errors. Paired 95% bootstrap intervals use the same resampled
indices for both methods. Wins count images with strictly lower
error. The sums retain the magnitudes of improvements and regressions.

| Candidate vs control | Reduction % [interval] | Wins of 64 | Sum saved | Sum lost |
|---|---:|---:|---:|---:|
| Mixed vs two slots | 21.31 [19.57, 23.06] | 64 | 0.02779 | 0 |
| Mixed vs wider two slots | 9.90 [6.13, 13.07] | 56 | 0.01292 | 0.00164 |
| Budget vs wider two slots | 11.65 [8.94, 13.91] | 60 | 0.01399 | 0.00072 |
| Budget vs mixed | 1.94 [−1.91, 5.25] | 40 | 0.00587 | 0.00388 |

All integer paths expand into dense bytes. There is no speed claim
for sparsity. Compare only files from the same run. The numeric
backend and its rounding can change the fitted weights across hosts.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52142458877) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/8febdd54602de791a13742cb6930d99b5a459041/.github/workflows/pavt-flux.yml)
with controls enabled · [Code tables](../../../scripts/pbqp_quartet_codec.py) ·
[Evaluation](../../../scripts/pbqp_generated.py) · [Samples](inputs.json) ·
[Files](fits.json) · [Scores](test.json) · [Host](cpu.txt).
