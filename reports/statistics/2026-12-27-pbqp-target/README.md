# Which quantity should a residual branch reproduce?

[Application group](../2026-12-27-pbqp-applications/README.md) ·
[Complete files](../2026-12-27-pbqp-packet/README.md) ·
[Effect of changing the code family](../2026-12-27-pbqp-coupling/README.md)

## Controlled change

These tests keep the 524,108-byte length, the algebraic alphabet,
six-sweep cap and integer decoder fixed within each comparison.
They change the calibration target. The two checkpoints share a
topology. Do not treat them as independent architectures.

Let Y contain the rounded input patches, w the proposed filter,
t the original pre-activation output minus the original bias,
and d the difference between the current shortcut and its reference.
All vectors below refer to one output channel and include every
calibration patch. A positive d means the shortcut now contributes
more to the sum. The three rules follow.

1. **Local** matches Yw to t, including on the last convolution of a branch.
2. **Skip** matches Yw to t−d at that last convolution. This is the
   previous complete-file fit. It targets the sum just before ReLU.
   No shortcut correction applies elsewhere.
3. **Center** also allows a change b in an existing bias. For a fixed w
   the minimizer is b = mean(t−d−Yw). Substitution leaves the squared
   norm of the mean-subtracted residual. For P patches the new Gram
   matrix is YᵀY/P − μμᵀ and the target vector is
   Yᵀ(t−d)/P − μ mean(t−d), where μ is the vector of patch-column means.
   It includes zero padding. This is a rank-one change of the original
   quadratic. No pair table or bias choices need enumeration.
   Bias-free upsampling convolutions retain the original objective.
   Save the corrected bias in its existing FP32 slot.

These formulas optimize a pre-activation target. Clipping, rectification
and downstream quantization may change the ordering between plans.
The direct per-channel check uses FP64 convolution and the actual
stored bias is checked again after rounding. We fit each plan from
its own preceding outputs. The experiment includes propagation through
subsequent layers. It does not isolate a fixed patch matrix.

## Outcomes and decision

For the mixed format, skip compensation alone reduced source MSE
on TAEF1 but increased it on TAESD3. Eliminating the existing bias
during the search reduced mean source MSE further on both. The
effect of centering has to be judged separately from the effect of
the code alphabet. It is not a new inference operation.

MSE × 10⁶ after clipping. The first pair compares each candidate with
its original FP32 output. The second compares it with the original
source photograph. The runs used the full 200-image BSDS500 test set
again. They diagnose the fitting procedure on that set. They do not
establish transfer to unseen data.

| Alphabet | Target | TAESD3 FP32 | TAEF1 FP32 | TAESD3 source | TAEF1 source |
|---|---|---:|---:|---:|---:|
| Dense | Local | 2469.30 | 4590.37 | 3579.33 | 5200.14 |
| Dense | Skip | 2477.95 | 4226.19 | 3623.07 | 4851.09 |
| Dense | Center | 2353.38 | 4208.10 | 3546.57 | 4844.40 |
| Two slots | Local | 2103.34 | 3946.17 | 2839.93 | 4542.56 |
| Two slots | Skip | 2059.41 | 3799.59 | 2870.56 | 4402.98 |
| Two slots | Center | 1891.48 | 3584.17 | 2717.26 | 4204.66 |
| Mixed | Local | 1329.29 | 3350.49 | 2680.20 | 3979.77 |
| Mixed | Skip | 1333.36 | 3075.57 | 2740.91 | 3727.51 |
| Mixed | Center | 1199.07 | 2987.50 | 2645.39 | 3646.46 |

Relative MSE decreases, 95% paired percentile intervals over 5,000
image resamples and counts of wins out of 200. Negative values mean
increased error. The last two comparisons switch code alphabets
with centering available to both.

| Mixed treatment and comparator | Reference | TAESD3 % | Wins | TAEF1 % | Wins |
|---|---|---:|---:|---:|---:|
| Skip vs local | FP32 | −0.31 [−0.91, 0.30] | 108 | 8.21 [7.48, 8.92] | 193 |
| Skip vs local | Source | −2.27 [−2.73, −1.84] | 42 | 6.34 [5.70, 6.97] | 190 |
| Center vs skip | FP32 | 10.07 [9.55, 10.62] | 200 | 2.86 [2.12, 3.61] | 137 |
| Center vs skip | Source | 3.48 [3.02, 3.96] | 184 | 2.17 [1.53, 2.79] | 133 |
| Center vs centered dense | Source | 25.41 [22.63, 28.42] | 200 | 24.73 [23.23, 26.31] | 200 |
| Center vs centered sparse | Source | 2.65 [1.69, 3.62] | 137 | 13.28 [12.50, 14.07] | 196 |

Centering changes both the quadratic and the stored bias. This
comparison alone cannot tell whether reoptimizing the codes was
necessary. Correcting a mean output error after quantization is an
established idea, as in [Nagel et al., ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.pdf).
Here the bias is eliminated before the discrete update. The measured
target includes errors in activations as well as weights.

## Replay

[TAESD3 records](taesd3/test.json) · [TAEF1 records](taef1/test.json) ·
[Fitting and checks](../../../scripts/pbqp_target.py) ·
[Workflow at the measured revision](https://github.com/Vokerlee/tensor-inference-experiments/blob/96d7f993f58d1eb0607a03a4e4ba9d069339f7dc/.github/workflows/pavt-target.yml) ·
[Run 52133628978](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52133628978).

Each file was fitted from the same eight OpenCV images. The 33
per-layer score checks for each plan differed from direct convolution
by less than 6e-13 in this capture. The simulator restored the original
calibration outputs of each fitted plan from the packet exactly. The
test used the integer reader on one CPU thread in batches of four. See
each host's compiler, CPU, packages, per-layer records and packet hashes
alongside its test file. Compare within a host because calibration can
vary under different arithmetic.

## Follow-up control with measured bias after fitting

Can cheap bias correction replace the discrete optimization? On the
same calibration and test split, compare three treatments with identical
file length, the same skip target and all three alphabets.

* Offset only keeps the weight-only initializer and corrects each
  existing bias using the mean error measured at the current layer.
* Post fits the discrete codes first with the original bias and then
  applies the same mean correction to that layer.
* Center eliminates the bias before fitting the codes, then restores
  the conditional minimizer. Transitions without bias use ordinary
  code fitting in both fitted treatments.

All plans pass their own actual output to the next layer. Values are
source MSE × 10⁶ after clipping. No external weights are changed.
These jobs are separate from the preceding host captures.

| Decoder | Code | Offset only | Post | Center |
|---|---|---:|---:|---:|
| TAESD3 | Dense | 9421.83 | 3628.82 | 3546.57 |
| | Two slots | 6340.07 | 2812.76 | 2717.26 |
| | Mixed | 4138.99 | 2690.55 | 2645.39 |
| TAEF1 | Dense | 10981.39 | 4874.57 | 4874.07 |
| | Two slots | 7881.16 | 4453.57 | 4168.34 |
| | Mixed | 7299.44 | 3778.63 | 3671.40 |

For mixed codes the source MSE reduction of post versus offset only
was 35.00% [32.92, 37.19] on TAESD3 and 48.23% [46.84, 49.58] on
TAEF1. The wins were 199 and 200 out of 200. This is the effect of
introducing the reconstruction search throughout the decoder while
retaining bias correction. It is not a comparison of solver speed.

Center versus post yielded a further 1.68% [1.30, 2.05] and 2.84%
[2.23, 3.45] with 157 and 150 wins. Against the FP32 outputs the
corresponding additional reductions were 10.40% [9.91, 10.92] and
3.82% [3.20, 4.45]. Thus the main gain comes from fitting the discrete
codes. The order of correction has a smaller effect on this split.

[TAESD3](bias/taesd3/test.json) · [TAEF1](bias/taef1/test.json) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52135000925) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/e0329a74c1534c6b350d4c11e1631208ed94605f/.github/workflows/pavt-target.yml).
Use the bias suite of the driver, four fit threads and one execution
thread. Runs are paired within the same machine and split. Per-image
values and layer statistics are retained beside the file hashes.
