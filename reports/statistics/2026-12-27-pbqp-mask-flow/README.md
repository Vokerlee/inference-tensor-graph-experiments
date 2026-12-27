# Does two-site PBQP help beyond a decoder readout?

[Application index](../2026-12-27-pbqp-applications/README.md) ·
[Signed mask objective and readout controls](../2026-12-27-pbqp-prune/README.md).

**Decision.** On TAESD3, use the static two-site selection as a
reference for fidelity to the dense decoder. Sequential correction
produced a different ranking when comparing reconstructions with source
images. A new combination must report both metrics.

## Coverage and setup

Process every 3 by 3 convolution inside all ten residual branches.
Each has 64 inputs and 64 outputs, hence 1,920 row problems across
30 layers. Each row selects a 2:4 mask for each of 144 channel
quartets at fixed kernel taps. Exactly 552,960 of 1,105,920 selected
coefficient positions are retained. The model's initial convolution,
upsampling transitions, skip paths, biases, final projection and
encoder remain unchanged. The retained values are the original FP32
weights. No inference-time speed claim is made.

Use eight OpenCV images to choose masks once. Verify the complete
sequential replays against the original calibration pass. Evaluate
on 100 disjoint [BSDS500 validation images](../2026-12-27-pbqp-uniform/manifest.json)
of size 128 by 128 after the common input transformation. All methods
use the same encoder inputs and checkpoint. This is a development
split already used in related experiments.

## Where the graph changes

Let X be the matrix of dense input patches, Y the current matrix of
patches and w the unchanged weight vector of one output. Let e be the
removed weights and d the current minus reference skip contribution,
zero except at the last convolution in a residual branch. The current
preactivation error after removal is

    r − Y e,    r = (Y − X) w + d.

The mean squared error over P patches is

    eᵀ H e − 2 eᵀ h + rᵀ r/P,    H = Yᵀ Y/P,    h = Yᵀ r/P.

For fixed Y the target contributes only a linear term and a constant.
This changes each unary field, leaving the edge matrices unchanged.
The identity is local, before ReLU. Later inputs can change when a
different assignment is selected. We checked each selected pair plan
against a direct convolution in double precision. Across all four
calibration procedures the maximum error in a row cost was below
1.31 × 10⁻¹¹. The signed integer objective uses scale 2⁴³.

The static controls take Y = X and r = 0. Single and pair use the
same three starts. Restart uses 16 traversal orders from every start.
Self uses the inputs of the already pruned network but sets r = 0,
preserving the local response to Y. Target keeps (Y − X) w. Residual
also includes d, which can partially compensate for the incoming error.
All three sequential methods use the same pair search.

## Full decoder results

MSE in units of 10⁻⁶. The first two columns compare with the dense
decoder. The third compares the clipped output with the original
RGB image. These are different objectives.

| Method | Before clipping | Clipped | Source image |
|---|---:|---:|---:|
| Wanda | 2374.79 | 2354.58 | 3479.20 |
| Single | 1623.20 | 1610.67 | 3027.34 |
| Restart | 1575.46 | 1564.51 | 3035.72 |
| Pair | 1507.01 | 1495.82 | 2993.40 |
| Self | 1573.52 | 1561.76 | 3044.64 |
| Target | 1617.93 | 1604.04 | 2343.42 |
| Residual | 1533.99 | 1521.79 | 2335.01 |

Pair reduces clipped MSE against the dense reference by 36.47%
[35.55, 37.53] versus Wanda and 4.39% [3.80, 5.00] versus restart.
It wins on 100 and 96 images, respectively. Relative to restart the
sum of favorable MSE differences is 0.006916 and the unfavorable sum
is 0.000048. Adding the skip correction lowers clipped deviation from
the dense output by 5.13% [4.79, 5.48] versus target alone. It does
not beat static pair on that metric. Comparisons use 5,000 paired
image resamples. A 2:4 mask with an apparently better reconstruction
can still differ more from the dense decoder. The test does not
establish perceptual superiority or transfer to another model.

## Replay

[Workflow](../../../.github/workflows/pavt-residual-mask.yml) ·
[Driver](../../../scripts/pbqp_mask_flow.py) ·
[Run 52122264673](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52122264673)
at `ac458d8e002ca7d4bb705a72ffec6b59f843d674`.
The [per-image errors](validation.json) include signed contrasts.
Per-layer mask strings, hashes, phase times and costs are in
[static](static.json.gz), [self](self.json.gz), [target](target.json.gz)
and [residual](residual.json.gz) gzip-compressed JSON. The label
alphabet is defined in the linked readout report. Static times cover
multiple selectors at once and should not be attributed to one solver.
See the [CPU](cpu.txt), [compiler](compiler.txt) and [packages](environment.txt).
