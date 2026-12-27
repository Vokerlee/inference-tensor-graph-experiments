# Can isolated changes predict a complete decoder?

No advantage in this pilot. We predicted lower held-out mean squared RGB
error than independent block selection. A second control used one direct
coordinate sweep. Each method had 21 calibration configurations per image
including its anchor, plus the same FP32 reference. Replaying a selected
plan for validation does not enter selection. The three constant placements
are additional controls. We stop if the joint score fails on both budgets.

## What was measured

The [earlier storage analysis](../2026-12-26-taesd-receiver/README.md)
identified three convolutions in a residual block. Here ten such blocks
are changed in the complete decoder, leaving the skip path and weights
in FP32. We use both pretrained TAESD and TAESDXL from the
[pinned source](https://github.com/madebyollin/taesd/tree/fdbae2df989db95761f482efb8977e1182fb68d2).
Each of eight calibration and ten held-out [OpenCV images](https://github.com/opencv/opencv/tree/49486f61fb25722cbcf586b7f4320921d46fb38e/samples/data)
is center fitted to 128 square RGB pixels and encoded by the matching encoder.
A held-out image is one observation. The models share images. This
convenience sample has no population interpretation.

One exceptional input per block uses eight bits with two four-bit inputs
(key 8), or four bits with two eight-bit inputs (key 4). Position zero
is the anchor. The first input uses a symmetric signed range since a
preceding convolution may produce negatives. The two ReLU outputs are
unsigned. Each image and convolution input gets its own peak scale.
Quantize and dequantize in FP32, round to nearest even. Code volume is
fixed across placements, without any memory traffic or timing claim.

## Test MSE against the same clipped FP32 decoder, in millionths

| Model | Bits per three inputs | Independent | Joint | Direct | Best constant in hindsight |
|---|---:|---:|---:|---:|---:|
| TAESD | 16 | 739 | 739 | 739 | 739 |
| TAESDXL | 16 | 1221 | 1221 | 1221 | 1221 |
| TAESD | 20 | 604 | 2336 | 558 | 374 |
| TAESDXL | 20 | 785 | 3509 | 764 | 728 |

The joint model squares the sum of the signed anchor error and each
isolated change in RGB. The diagonal model drops cross terms between
changes. Both retain the anchor term. Joint steepest descent on one or
two blocks from the diagonal choice attained the enumerated model
minimum over 59,049 plans in these four instances. The model failed
before testing transfer. On TAESD at 20 bits, placing four bits last
everywhere predicted 0.07312 calibration MSE but measured 0.000614.
Direct search tries both alternatives per block in execution order.
Reopen only with a different approximation or an actual-output safeguard.

## Reproduction

The [workflow](../../../.github/workflows/pavt-images.yml) pins source and
input revisions and runs the [script](../../../scripts/pbqp_decoder.py)
with CPU PyTorch. From the repository root with its inputs in `inputs/`,
run `python -B scripts/pbqp_decoder.py inputs out`. The two files
[TAESD](taesd.json) and [TAESDXL](taesdxl.json) contain the response Gram
matrices, plans, calibration values and per-image held-out errors.
No previous solver dataset or CUDA timing was used.
