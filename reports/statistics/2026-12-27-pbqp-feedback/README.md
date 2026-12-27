# Which rounding decisions need a second visit?

[Exact byte expansion](../2026-12-27-pbqp-grid/README.md) ·
[Conditional updates](../2026-12-27-pbqp-prefix/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Prefer a forward pass over groups of four as the first implementation
for preserving the FP32 decoder. It improved fidelity on all 200 images
of each decoder against both scalar dense feedback and two-slot block
feedback. Five additional discrete sweeps after that pass helped TAEF1
and did not help TAESD3. Against the **source photographs** the two-slot
method won on TAESD3. Which reference matters depends on whether the
task is reproducing a deployed decoder or reconstructing a photograph.

## Why this control?

When changing one weight, keeping all other weights fixed ignores the
ability of later decisions to absorb its error. Feedback rounding is a
strong alternative. The scalar control follows the curvature feedback
principle in [GPTQ](https://arxiv.org/abs/2210.17323) with the 1% damping
in its [implementation](https://github.com/IST-DASLab/gptq/blob/main/gptq.py).
Block feedback is related to [BlockLDLQ in QuIP#](https://arxiv.org/abs/2402.04396).
These are controlled adaptations. We use a corrected regression target,
the same original order of columns, a comparison with the initial codes
and the stored scales. There is no Hadamard rotation, fine-tuning or
claim to outperform either full system.

## Eliminate the undecided suffix

Use the per-channel loss ||Yw−t||²/P with Y the current rounded
patches and t the original output before bias minus any change
in the shortcut. H = YᵀY/P and b = Yᵀt/P. The code variable for each
four weights chooses one label in a pairwise problem. Add
λ||w−w₀||² for the continuous relaxation, with w₀ the original weights
and λ = 0.01 mean(diag H). In general b differs from Hw₀.

Factor H + λI = UUᵀ with U upper triangular by reversing both axes
before and after Cholesky. Solve Ua = b + λw₀. Up to a constant
the objective is ||Uᵀw−a||². After a prefix of decisions the next
group B has a remaining target r containing a minus the contribution
from the chosen prefix. The undecided suffix can fit every later
coordinate of the transformed target exactly if allowed real values,
since its diagonal block is invertible. It cannot change earlier
coordinates. Thus for code z and step s minimize

    ||s U_BBᵀ z − r_B||².

This costs a 4 by 4 quadratic with the same conditional last-coordinate
solver used for discrete changes. Update r for the next group by
subtracting the contribution just chosen. The scalar dense control
uses one coordinate and rounds to the nearest integer in [−4, 3].
The lower bound for each prefix is exact for its continuous suffix.
It does not prove optimality after rounding that suffix.

We compare the complete proposal with the initial codes **per output
row** under the undamped loss and retain the cheaper row. Further
sweeps use the original undamped pairwise objective. All methods use
the same initial step rule within each format and the same portable
L = 63 expansion constraint on both hosts. There are 33 internal
convolutions and two boundary convolutions per 524,108-byte file.

## Same images and reader

Source and FP32 deviation are MSE × 10^6 for the 200 BSDS500 test
images at 128 × 128. Each model sees its own fixed encoder outputs.
These are the existing test images used for the earlier comparisons.
Local starts from the nearest codes and performs up to six alternating
sweeps. Block uses the triangular pass only. Refine starts with block
feedback and performs up to five more sweeps. Scalar is available
only for the Cartesian dense code.

| Format | Search | TAESD3 source | Deviation | TAEF1 source | Deviation |
|---|---|---:|---:|---:|---:|
| Dense | Scalar | 3420 | 1987 | 4371 | 3659 |
| Dense | Block | 3512 | 2085 | 4332 | 3617 |
| Dense | Local | 3566 | 2412 | 4859 | 4237 |
| Dense | Refine | 3624 | 2190 | 4029 | 3312 |
| Two-slot | Block | 2564 | 1440 | 3662 | 2982 |
| Two-slot | Local | 2887 | 2084 | 4434 | 3839 |
| Two-slot | Refine | 2548 | 1351 | 3382 | 2678 |
| Mixed | Block | 2627 | 886 | 3112 | 2308 |
| Mixed | Local | 2708 | 1319 | 3682 | 3030 |
| Mixed | Refine | 2637 | 890 | 3034 | 2232 |

Relative reductions for mixed block feedback, in percent. Brackets
give percentile intervals from 5,000 paired image resamples of the
ratio of sums. A negative reduction is a loss.

| Comparison | TAESD3 | TAEF1 |
|---|---:|---:|
| FP32 deviation vs scalar dense | 55.43 [51.96, 58.75] | 36.93 [35.23, 38.69] |
| FP32 deviation vs block two-slot | 38.52 [37.84, 39.22] | 22.60 [21.79, 23.45] |
| FP32 deviation vs local mixed | 32.84 [32.04, 33.66] | 23.84 [22.98, 24.77] |
| Source vs scalar dense | 23.19 [19.96, 26.58] | 28.81 [27.16, 30.59] |
| Source vs block two-slot | −2.46 [−3.14, −1.74] | 15.02 [14.32, 15.74] |
| Source vs local mixed | 2.97 [2.25, 3.74] | 15.48 [14.70, 16.32] |

On TAESD3 mixed block beat two-slot block on only 72 of 200 source
images but on all 200 comparisons to FP32. Equivalence of these
two evaluation criteria is therefore untenable. On TAEF1 both counts
were 200. Additional sweeps lowered deviation on TAEF1 by 3.29%
[2.40, 4.16] but the change on TAESD3 was −0.53% [−1.29, 0.18].

## Costs and checks

The mixed block solver used 0.23 s and 0.30 s of native code selection
plus 0.48 s and 0.57 s of factor preparation. The mixed local solver
used 1.24 s and 1.57 s without factors. These are single calibration
runs including all 33 inner layers. The complete checked export times
were 12.5 vs 13.1 s and 22.1 vs 22.8 s. The scalar solver alone took
about 0.04 s. The two-slot pass took 0.08 and 0.10 s. The more expressive
format costs more to fit. There is no repeated timing claim here.

Each layer validates both factor identities, the damped objective
for the initial and proposed rows and four independent enumerations
on the first row. Direct convolution checks the undamped loss for
every accepted output row. Every file is read back, then tested with
exact integer expansion and the same oneDNN reader at batch one.
The calibration uses four CPU workers and evaluation uses one thread.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52137072303) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/6e3ee127cc2e1d17678c370a03ec4371e1fc703a/.github/workflows/pavt-feedback.yml) ·
[Driver](../../../scripts/pbqp_feedback.py) ·
[CPU solver](../../../scripts/pbqp_quartet.cpp) ·
[TAESD3 on Xeon 6975P-C](taesd3/) ·
[TAEF1 on EPYC 7763](taef1/).

See fits.json for row acceptance counts, costs, internal checks,
file hashes and layer timings. See test.json for per-image errors
in sorted input order, paired intervals, win counts and sums of
improvements and losses. Neither checkpoint saw generated latents
in this comparison.
