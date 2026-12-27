# Does full eight-bit calibration repair the ranking?

[Prediction](../../../data/pbqp-anchor-20261227/README.md) ·
[Prior anchor](../2026-12-27-pbqp-decoder/README.md) ·
[Application group](../2026-12-27-pbqp-applications/README.md) ·
[Inputs and workflow](../../../.github/workflows/pavt-anchor.yml) ·
[Replay program](../../../scripts/pbqp_anchor.py)

Changing the reference does not give a consistent advantage over the
independent model. Stop this family of anchor changes. Both models
retain ten three-option variables. The 31 calibration runs use an
all-eight-bit reference and 30 one-input substitutions to four bits.
The joint search enumerates the score of every plan with exactly one
substitution in each block. The independent alternative drops all
interactions between changes. The coordinate baseline spends 23 real
configurations including three uniform placements. See the [TAESD](taesd.json)
and [TAESDXL](taesdxl.json) plans, Gram matrices and individual errors.

| Held-out mean squared RGB error × 1,000,000 | Independent | Joint | Direct | Always last |
|---|---:|---:|---:|---:|
| TAESD | 466.63 | 470.59 | 474.42 | 462.85 |
| TAESDXL | 719.55 | 719.55 | 714.97 | 730.30 |

The test uses 12 new [scikit-image inputs](https://github.com/scikit-image/scikit-image/tree/e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae/skimage/data)
with the same preprocessing, checkpoints and eight calibration images.
Since both the reference and evaluation images changed, differences from the
old table do not isolate an anchor effect. Compare policies within this table.
An improvement over direct calibration on just one decoder cannot justify
the extra work when a constant placement also improves on it.

Run `python -B scripts/pbqp_anchor.py inputs out` with the inputs and
versions in the workflow. The [capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52102121007)
uses CPU inference only. Preserve these as dense objective instances
for testing solver correctness. A lower modeled score cannot establish
a better image without deployment evidence.
