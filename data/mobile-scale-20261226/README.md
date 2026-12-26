# Frozen test of early scale predictions at an edge projection

**Date.** 26 December 2026 UTC. This transfer test concerns one
conditional program and two ways of feeding it. It is fixed before
inspecting the checkpoint tensors, image or trace results.

## Prediction

Use the last 320 to 1280 pointwise projection in the
[timm MobileNetV2 checkpoint](https://huggingface.co/timm/mobilenetv2_100.ra_in1k/tree/5afa12513b048c79b9147a5d210e9bdc50035481)
and [definition](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/efficientnet.py#L600).
The choice is based on the public shape. This is a new domain
for the scale program, not a random architecture sample.

Predict that the row rank remains 320 after symmetric per-output
W8 rounding and that every input is visible in each 128-output
panel. A missing row in one panel invalidates the blanket lower
bound for that panel. A zero determinant for one minor alone
does not refute full rank.

Round the head input once to BF16. For each arriving row take
the smallest power of two covering the magnitude of the current
prefix in seven positive steps. The final reference divides
every input by the final step and rounds to nearest even. Use
the exact same integer weights, dot products and output owners.

At most four shifts of the prefix exponent can give a nonzero
digit. Predict distances 0 through 3 on four consecutive sets
of 64 channels. Leave 64 untouched. After the final exponent
is known, omit the matching set and concatenate differences
on the other three with the 64 untouched final digits. A shift
of at least four discards the prediction and returns zero for
that row. Every late operand must fit signed INT4.
One wrong integer, including in an independent exhaustive
check of the nonnegative BF16 range at a normalized step,
rejects equivalence. Compare all head outputs, then the
classification logits against the same delayed quantizer.
Check a wrong repair which omits the subtraction. It must
change at least one head entry to count as a useful control.

## Program controls and stopping rule

Assume one 256-input by 128-output matrix issue per tick,
ordinary integer accumulation and a separate source of final
scale. With 49 rows the complete delayed matrix needs 980
issues. A fully prepared row needs ten late issues instead
of twenty if it survives. The last row may always wait.
For the 48 earlier rows the largest predicted reduction is
480 late issues relative to a dense wait with all rows live.
The prepared results occupy at most 245760 bytes at four
bytes per accumulator. Report actual surviving rows, peak
and final scale, aligned weight footprints and an issue
calendar. Price retirement, feed and setup assumptions
separately. No timing measured on the host counts as hardware.

Use a serial producer on the same matrix engine as a negative
control and an independent 12-tick row feed as a positive
overlap opportunity. A scale known at the start permits
ordinary early work. Compare this control and the cost of
retaining all four possible answers. No cycle improvement
is predicted for a fully occupied shared matrix unit.
Failure of a resource check limits the claim even at equal
outputs.

Use only the pinned checkpoint (14184144 bytes, SHA-256
`55ea4fb3a96010b933710ebf44fc965b070d5cd054d3f35e44f2d1320b4a714e`)
and one [scikit-image astronaut input](https://github.com/scikit-image/scikit-image/blob/a160f384523ac70173d069954b7084bee79fb68e/skimage/data/astronaut.png)
(Git blob `834cda0012478c5edc8d43bade96d315dedeaab4`).
Use a 256 pixel bicubic resize, 224 pixel center crop, standard
ImageNet normalization, a CPU implementation of the published
blocks and evaluation batch normalization. A single input tests
the interface and its controls. It cannot measure accuracy or
establish how often an overlap opportunity occurs.

Stop after this transfer. Report failures and distinguish
analytic bounds, program equivalence and modeled timing.
No network selection or tuning after opening the data.
