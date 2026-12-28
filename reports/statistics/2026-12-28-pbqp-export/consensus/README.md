# Do nine local starts agree on a suboptimal cost?

[Export study](../README.md) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52294464204) · [Implementation](../../../../scripts/pbqp_consensus.py) · [Check](../../../../scripts/pbqp_consensus_check.py)

Run `python3 -B -S scripts/pbqp_consensus_check.py` from the experiment
root. Each of the two models has two independent fits on disjoint
sets of eight calibration photographs. The models share the image
sets. Each fit yields 33 layers with 64 output channels per layer.
Within a fit all methods receive the same input tensors. Exact
assignments determine the input to the next layer. The experiment
compares local decisions and graph processing time under fixed inputs.

Each channel graph has nine starting assignments, one per rotation.
After single-position descent and best strict pair updates to
convergence, accept the answer when the nine final **costs** agree.
Otherwise solve the original problem by exact residual search.
The log also records whether all nine resulting coefficient vectors
coincide. Repricing each local assignment independently tests the
reported costs against the original integer graph during capture.

We charge the selective method for volume ordering, the full
factorization for all 64 channels and the local fits, even for
disputed channels that subsequently enter exact search. Four CPU
workers process independent rows. Each layer has two warm-up rounds
and twelve random permutations of the three methods. Sum times
over the layers by round index. Medians use those twelve sums.
The comparison excludes proposal generation and file operations.
The exact file was reloaded and compared with its pre-export output.
No selective file quality or wall-clock export speedup follows.

For a control, call the exact solver on as many channels per layer as
the rule, drawing without replacement uniformly among the 64. If a
layer has d disputes, each positive gap from pair descent survives
with probability (64 − d)/64. The checker sums the resulting exact
expectations. No random samples or learned thresholds are involved.
