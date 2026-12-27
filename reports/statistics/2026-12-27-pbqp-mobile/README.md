# Do layout and precision need to be chosen together in MobileNetV2?

[Application guide](../2026-12-27-pbqp-applications/README.md) ·
[Runtime](../../../scripts/pbqp_kernel_runtime.py) · [Optimizer](../../../scripts/pbqp_kernel_plan.py)

## Result

At one quarter of the proxy budget, charging for conversions yielded
a 1.095× paired median speedup over ignoring those costs on this host.
**Every joint plan was also found by keeping channels last.** Neither
sharing a reordered input nor optimizing precision and layout together
beat that strong control. The comparison with independent kernels alone
overstates the value of the search.

## Choices and graph

Use the [pretrained MobileNetV2 checkpoint](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth)
with the ImageNet V2 preprocessing recipe. Leave the first two feature
modules, last convolution and classifier fixed. For each of 16 inverted
residual blocks, fold evaluation batch normalization into convolutions.
Choose five alternatives for each of expansion and projection and
two for the depthwise filter. The pointwise alternatives are FP32
convolution in NCHW or channels-last, a matrix product on C by HW
storage, a linear layer on HW by C storage, or a dynamic quantized
linear layer on HW by C storage. The latter uses FBGEMM, per-output
signed byte weights, activation quantization at execution with reduced
range and FP32 output. Report this as dynamic INT8 with reduced range.
Weights are packed before the timer. Both depthwise choices use FP32.

Each grouped PBQP node has 50 labels. Its local cost includes the
three operators, nonlinearities, internal format changes and residual
addition. Its incoming cost depends on the preceding output format.
If both expansion and the shortcut addition need the same converted
input, create that copy once. With two layouts this costs one conversion
if either consumer needs the other layout. The duplicate-cost control
prices the two uses separately. All executed paths share actual copies.

## Quality and exact search

For each block, quantize only expansion, only projection or both.
Measure mean squared logit deviations from the all-FP32 plan on
eight calibration images. One unit is the sum of the sixteen both-site
errors divided by 256. Round each error up to integer units. Use
0, 25, 50 and 100 percent of the summed both-site units as caps.
These fractions are a sensitivity analysis, not quality guarantees.
The budgeted problem adds a global constraint to PBQP. The chain
recurrence keeps the cheapest prefix for each output format and
budget used. It is exact for these measured costs and discrete units.
Check against 2,500 plans on an adjacent pair including a residual.

Independent selection ignores format changes while solving. The separate
method optimizes precision with channels last, then reoptimizes kernel
choice with those precision decisions fixed. The joint method is free
to change both. The fixed channels-last method and the duplicate-cost
control returned the joint plan at all four caps, as did separate
selection. All methods use the same calibration and timing tables.

## Measured execution

One AMD EPYC 9V45 thread. Profile costs by 21 samples after three
warm-ups. Solve before loading the ten other OpenCV images. Check pure
FP32 paths against the original network. Time each unique full path
in 50 paired rounds after four warm-ups, with the same input but a
shuffled execution order in each round. Report median milliseconds.
The paired ratios use the 50 time ratios and 95% descriptive bootstrap
intervals. Each image supplies five repeated rounds. Agreement counts
matching top predictions with FP32, not classification accuracy.

| Cap | Dynamic sites, joint / independent | Joint ms | Independent ms | Paired speedup | Joint logit MSE | Agreement |
|---|---|---:|---:|---|---:|---:|
| 0% | 0 / 0 | 8.649 | 9.342 | 1.086 [1.073, 1.091] | <0.0001 | 10/10 |
| 25% | 21 / 21 | 6.632 | 7.232 | 1.095 [1.081, 1.108] | 0.0019 | 9/10 |
| 50% | 27 / 27 | 6.153 | 6.442 | 1.046 [1.031, 1.059] | 0.0028 | 9/10 |
| 100% | 31 / 31 | 5.832 | 5.832 | same path | 0.0054 | 9/10 |

The fixed FP32 channels-last convolution and linear plans took 8.696
and 8.564 ms. Quantizing every pointwise operator took 5.897 ms with
0.0055 logit MSE and 8/10 agreement. The independent 50% plan had
0.0032 logit MSE and 10/10 agreement. Agreement and logit error are
different objectives. The all-quantized plan and the 100% plan are
distinct because quantization may cost more than FP32.

Profiling and calibration took 4.34 s. Planning all controls and checks
took 0.29 s. These exclude setup and packing. The objective prices
the variable part of the network. The reported execution times include
the fixed modules. There is no demonstrated amortization advantage over
the channels-last control.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52169260123) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/5eae33c3c4176e8c4a20f2f5be6b6070bc9bf3c9/.github/workflows/pavt-kernel-plan.yml) ·
[Plans, costs, input hashes and timings](plans.json).
