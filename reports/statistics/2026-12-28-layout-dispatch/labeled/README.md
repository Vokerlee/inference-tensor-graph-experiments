# Decisions on labeled input images

[Dispatch guide](../README.md) · [Fallback theorem and example](../recovery/README.md) · [Capture](../../../../scripts/layout_guard_images.py) · [Replay](../../../../scripts/layout_guard_check.py)

[Portable policies with live and matched approvals](policies/README.md)

## Intended use

A controller can veto INT8 after observing an activation. If it may
substitute FP32 for an unavailable request, call the menu before
dispatch. If the exact requested mask is binding, this experiment
cannot justify a substitution. Compare the next-request procedure in
[the independent controller](../immediate/README.md).

We test a veto to exercise the interface. At the input to each of
twelve ResMLP blocks we divide the maximum absolute activation by the
root mean square. All three products request INT8 when the ratio is
at most a fixed block threshold and FP32 otherwise. Thresholds are
the 75th smallest observations on 100 training images, the first
ten filenames per class, with an FP32 reference. No validation label
chooses a threshold, selects a kernel or enters an activation test.

## Setup

Use the original 1,000 classifier outputs. Map the ten
[Imagenette2-320 classes](https://github.com/fastai/imagenette)
to the [ImageNet indices](https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json)
by WordNet ID. Test all 3,925 validation images. Image loading,
transforms, profile capture, compilation and offline checks are outside
timing. Every Python decision and activation check needed by a policy
runs inside the measured interval. Each method sees each image once per
thread setting, in shuffled order after six warm-up images. The one-
and two-thread captures share the examples. They do not form separate
accuracy samples.

| Policy | Decision |
|---|---|
| fp32, int8 | One precision for all controlled products, route fixed before inference |
| latch | Use the recoverable table until the first FP32 decision, then stop testing |
| product | Choose between masks 0 and 7 only on blocks where an optimal independent menu allows both |
| guard | Use the conditional table with all eight slots, requesting 0 or 7 and reverting to 0 if necessary |
| greedy | Serve each request unchanged with a cheapest immediate kernel, charging restoration in the last block |

The product policy skips a test where only FP32 is exposed. The latch
skips tests after stopping. Other paths can produce different activations
and later requests. Check planning cost against the offline minimum for
the **same realized word**. A route comparison between two different
words cannot isolate the effect of kernel selection.

## Files

Each validation row holds the filename, source label and six records.
The entries in a record are requested and executed binary words, predicted
index, profiled sum, offline minimum, identical-route flag, identical-logits
flag (−1 where not checked) and measured nanoseconds. The first block
occupies the low bit. A set bit represents mask 7. A request at a skipped
test is recorded as zero. Each profile retains the costs, independent
menus and packed conditional table. Training metadata supplies the
thresholds' source observations and a separate manifest of validation
filenames and class identifiers.

The [primary capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52397337021)
validates every class index before execution. The
[pilot](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52395145167)
uses the same label map. The checker verifies both source
mappings and joins every row to the primary manifest by filename and
order. It checks every class, including gas pump (571) and golf ball (574).
These runs repeat the timing and profile capture on the same images.

    python -B -S scripts/layout_guard_check.py

Check 45 verifies all routes, prices, thresholds and label mappings.
It recomputes timing summaries and paired top-1 counts from stored
measurements. It does not evaluate the network. The
[hosted workflow](../../../../.github/workflows/layout-guard-images.yml)
runs the classifier with pinned software and weights.
