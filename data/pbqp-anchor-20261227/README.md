# Fixed-payload decoder transfer

The [earlier comparison](../../reports/statistics/2026-12-27-pbqp-decoder/README.md)
failed at 20 bits. Use all eight bits as the common reference for
isolated changes to four bits. This costs 31 calibration configurations.
The reference is outside the final feasible set. Each selected block
still has exactly one four-bit activation and two eight-bit activations.

Predict that the joint model improves on independent selection for both
models on the 12 new scikit-image samples. Compare to the best of three
constant patterns on calibration followed by a direct coordinate sweep
(at most 23 evaluations). The strong control gets fewer evaluations.
A win over only the earlier poor anchor does not justify a deployment.
Keep both checkpoints and the original eight calibration images. Report
all six plans, even when identical. End this series if the new model
still loses to simple controls. No claims of independent model transfer.
