# Does the minimum of the fitted PBQP predict a better decoder?

At the payload of uniform A6, redistributing bits helps on all four
decoders. The dense pair model loses to the simpler unary allocation
on all four. Keep this failure separate from the independent check
of the solver below.

## Frozen comparison

Use the [captured A8, A6 and A4 responses](../2026-12-27-pbqp-sat/README.md)
and [volume curves](../2026-12-27-pbqp-groups/README.md). Every method
uses the same sites, real checkpoint and quantizer. Count just the
stored activation codes once at each selected convolution input.
The dynamic program minimizes the same unaries as the joint solver,
including the linear term against the A8 error. The joint plan also
uses every off-diagonal interaction. Both plans satisfy the same exact
integer equality as all A6. Freeze all choices before opening any of
the 100 BSDS500 validation images.

Mean squared deviation from the same decoder in floating point,
in units of 10⁻⁶ after clipping. Intervals use 5,000 paired resamples
of images and show the relative decrease of the joint plan against
the unary plan. The last column counts individual joint wins and
losses. Image identifiers and hashes are in [manifest.json](manifest.json).

| Model | Payload bits | A6 | Unary | Joint | Joint vs unary, % [95%] | W / L |
|---|---:|---:|---:|---:|---|---|
| [TAESD3](taesd3.json) | 37,453,824 | 401.92 | 130.84 | 152.64 | −16.66 [−20.10, −13.46] | 4 / 96 |
| [TAEF1](taef1.json) | 37,453,824 | 662.98 | 193.74 | 273.12 | −40.97 [−43.58, −38.29] | 0 / 100 |
| [TAEQI2_1](taeqi2_1.json) | 10,911,744 | 476.19 | 198.65 | 344.88 | −73.61 [−77.66, −69.26] | 0 / 100 |
| [TAESANA](taesana.json) | 38,117,376 | 552.87 | 120.42 | 193.03 | −60.30 [−64.95, −55.95] | 0 / 100 |

Against A6 the joint decreases are 62.02%, 58.80%, 27.58% and
65.09%. TAEQI2_1 has an opaque alpha input and four output channels.
Restricting to RGB gives 630.06, 263.80 and 458.59 in the same units.
The ranking persists. Each JSON includes the choices, surrogate score,
per-image errors and separate sums of gains and losses.

These are CPU fake-quantization measurements. Scales, metadata,
packing, traffic and schedule-dependent reuse are outside the payload.
No conclusion about inference time, generated image quality or unseen
architectures follows. Interactions measured around a single A8 plan
can fail when many downstream quantizers change their rounding. The
comparison establishes the misranking but does not identify its cause.

## Independent integer control

[CP-SAT decisions](decisions/checks.json) rebuild the objective from
raw Gram entries. For each of the four networks, two or three precision
choices and each quarter, half and three-quarter saving (rounded down),
ask if an assignment can improve the incumbent by at least one integer
unit. No local mask elimination is used. CP-SAT proves infeasibility
for all 12 binary decisions and the first quarter on the three smaller
ternary instances. The other nine results are UNKNOWN at eight seconds
per solve on one worker. No counterexample was returned. This verifies
15 points, leaving the other nine without external confirmation.

## Reproduce

* [Frozen decoder evaluation](../../../.github/workflows/pavt-uniform.yml),
  [run 52114908460](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52114908460),
  revision `4273fccbc2239fae112c2760ce7eb7ca123c3e4d`.
* [Independent integer control](../../../.github/workflows/pavt-decision.yml),
  [run 52114588144](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52114588144),
  revision `0bed87c27a1b043f678e64a0bea0f9d09e0ec3f2`.

Each directory includes its own host and package manifest. A useful
next control must improve on the unary plan or reduce the cost of
selecting it at matched quality. Repeating the uniform comparison alone
cannot establish a benefit from pair factors.
