# Swin2SR classical super-resolution ×2

[Model paper](https://arxiv.org/abs/2209.11345) ·
[Pinned checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52) ·
[Transformers implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/swin2sr/modeling_swin2sr.py) ·
[Broadcast evidence](../../reports/statistics/2026-12-30-swin2sr-broadcast/README.md) ·
[Shared assignment test](../../reports/statistics/2026-12-30-joint-broadcast/README.md)

## Graph location

The classical ×2 model uses a subpixel reconstruction head. A projection
to 64 channels and a leaky rectifier precede a dense 3×3 convolution.
That convolution emits 256 channels. PixelShuffle maps the four phases
per output feature to distinct sites at twice the input resolution.
A final convolution reads the 64-channel result. The permutation is
invertible, whereas the final convolution need not preserve all entries.

## Evidence boundary

The study uses `upsample.upsample.convolution_0.weight` only. It tests a
proposed W4/A4 integer operator on free valid windows. The public source
weights are FP32. Neither the integer mode nor the requirement to preserve
every integer output is attributed to the deployed model. No full images,
distributional quality measurements or hardware timings were collected.
The certificate is for this operator before bias and scale restoration.
