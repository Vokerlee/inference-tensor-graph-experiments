# Matrix ordering and dynamic precision in ResMLP-12

[MobileNetV2 control](../2026-12-27-pbqp-mobile/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md) ·
[Axis kernels](../../../scripts/pbqp_axis_runtime.py) ·
[Shared planning recurrence](../../../scripts/pbqp_kernel_plan.py)

## Result

A mixed plan used 31 of 36 dynamic integer products and kept five in
FP32. Its 16.20 ms median was between a fixed FP32 path at 57.46 ms
and the 11.98 ms integer path. Its logit MSE was 0.148 versus 0.574
for all 36 dynamic sites. At this cap the independently optimized groups
and the precision-first method also produced this exact mixed plan.
The result supports a useful operating point. It gives no evidence that
joint selection is necessary to find it.

## Why this graph

The [pretrained model](https://huggingface.co/timm/resmlp_12_224.fb_in1k/tree/59a4112ca93db165fd828bef7d47d758ad84295b)
mixes 196 tokens and 384 channels on alternate axes in each of 12
residual blocks. Follow the [reference operations](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/models/mlp_mixer.py).
The token matrix multiplies the activation on the left. The two
channel projections act on the right, with a GELU between them.
Either physical orientation can represent the same mathematical matrix.
A change of orientation incurs a contiguous transpose. A view alone is
insufficient for a contiguous reduction axis in the integer linear path.
Every block in this test includes affine transforms and both residual sums.

Each of the three operations can use one of two FP32 implementations or
a dynamically quantized linear kernel. FP32 uses a linear layer or a
matrix product with bias in the opposite orientation. The FBGEMM
alternative packs signed byte weights with a separate scale per output
and quantizes activations at execution with reduced range. We return
FP32 activations. Pack weights before timing. A label specifies the three
choices, giving 27 labels per block. In the stored paths, 0 means tokens
by channels, 1 means channels by tokens, and 2 means dynamic INT8.
The latter requires channels by tokens for the first operation and
tokens by channels for the other two.

## Optimization

Measure complete labels, including internal transposes and reuse of
skip inputs, on the FP32 prefix outputs of one calibration image.
Price a boundary transpose only when the previous label's output
orientation differs from the next input. The embedding and classifier
both use tokens by channels. Use 21 samples after three warm-ups.
For each block and each of the seven nonempty subsets of quantized
products, change only that block in an otherwise FP32 model and
measure mean squared logit change on eight calibration images. For
this estimate keep all FP32 products in the first orientation.

Use the [same rounding and discrete budget convention](../2026-12-27-pbqp-mobile/README.md)
as MobileNetV2, over all 12 blocks. A cap of 25% limits an additive
estimate of output drift. It does not specify a fraction of integer
operations or bound the realized error. The chain recurrence eliminates
blocks in order, preserving output orientation and units spent. Check
the minimum by enumerating the first 729 paired alternatives on a
two-block prefix. Replay every archived MobileNetV2 plan to verify that
the common implementation produces the earlier choices.

The independent method includes all internal costs but drops the
boundary transposes. Natural orientation restricts the token product to
channels by tokens and the two channel products to tokens by channels.
The separate method first chooses precision with natural orientations,
then reoptimizes the layouts while holding those precisions fixed.
The joint method optimizes the full measured chain and discrete budget.

## Test

One AMD EPYC 9V45 thread, batch one. All plans fixed before loading the
same ten held-out OpenCV inputs as the MobileNetV2 control. Resize the
short side to 256 and take the central 224 square using bicubic sampling.
Compare logits with an FP32 execution using the original sequence of
transpose views and linear layers. Time full paths with the embedding,
classifier, dynamic quantization and copies included. Shuffle distinct
paths within each of 50 paired rounds after four warm-ups.

| Choice | Dynamic products | Median ms | Logit MSE | Top-1 agreement |
|---|---:|---:|---:|---:|
| Fixed tokens by channels | 0 | 57.46 | <0.0001 | 10/10 |
| Fixed channels by tokens | 0 | 61.25 | <0.0001 | 10/10 |
| Joint, 0% | 0 | 57.82 | <0.0001 | 10/10 |
| Joint, 25% | 31 | 16.20 | 0.148 | 8/10 |
| Joint, 50% | 32 | 14.26 | 0.330 | 9/10 |
| Joint, 100% and full integer | 36 | 11.98 | 0.574 | 6/10 |
| Quantize channel products only | 24 | 13.53 | 0.595 | 7/10 |

The 25% path quantized every product in blocks 1–8, both first
products of block 9, both channel products in blocks 10 and 11,
and the last product in block 12. Preserving these five FP32
products reduced output distortion despite quantizing more sites
than the channel-only control. The latter was faster.

Compared with natural orientation, the paired median speedups were
1.018×, 1.017×, 1.019× and 1.000× in order of increasing cap.
Reoptimizing orientations after fixing precision recovered the joint
plan at **every cap**. At the two intermediate caps, even dropping
boundary costs found the same plan. In the pure FP32 case the
fixed tokens-by-channels path was slightly faster than the predicted
minimum. Measurement noise and omitted execution costs matter at
this scale. Calibration and profiling took 66.09 s, solving all
policies and controls took 0.025 s. A one-off inference would not
recover this profiling cost.

The images have no class labels in this experiment. Agreement with
the original model is not accuracy. The timing comparisons concern
one host session and repeated inputs.

[Plans and records](plans.json) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52170019093) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/2ff8c9ac131da89e7ceb2d8233f4e39b5433db83/.github/workflows/pavt-axis.yml).
