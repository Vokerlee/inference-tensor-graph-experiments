# Which bound survives a third activation width and six resolution groups?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Graph capture and independent controls](../2026-12-27-pbqp-sat/README.md) ·
[Original exchange argument](../2026-12-27-pbqp-domains/README.md).

**Decision.** For large surviving domains, order branches by a bound for
the *remaining volume*. The direct traversal attractive on the initial
30 binary sites would face almost 13 trillion surviving tuples on the
48-site ternary instance. These results concern the integer surrogate
after calibration. They give no speedup for image reconstruction.

## Changes to the optimization problem

The frozen captures measure the difference from an all-A8 anchor for
each isolated A4 or A6 input. Within each residual group, weights are
activation element counts divided by their greatest common divisor.
Let the option value be the number of steps saved (0 or 1 for A8/A4,
0, 1 or 2 for A8/A6/A4). One step saves four or two bits, respectively.
All objective coefficients are rounded at scale 1e12. At each pair of
equal-weight sites compare any two assignments with equal sum of option
values. In particular (A4,A8) and (A6,A6) preserve volume.

The change in unary costs and the pair's mutual cost is exact. For each
other site take the maximum of the **joint** change on its two incident
edges over its options. Adding those maxima bounds the cost change over
all possible completions. A strictly negative result forbids the old
pair, so partial masks containing it need no expansion. For complete
local masks, substitute the known options inside the group and bound
only the exterior. No deleted option can belong to a minimizing plan.
[Groups and signed pair tables](../../../scripts/pbqp_groups.hpp).

## Two ways of bounding the remaining cost

Move row minima of each pair table into the corresponding unary costs,
then do the same for residual column minima. This preserves the score
and leaves only nonnegative interactions. Visit the largest-volume
groups first. A dynamic program lower-bounds the cost of the unassigned
groups for each attainable remaining volume by retaining their adjusted
unary costs. The initial implementation checks every option for
compatibility with the residual volume at every visited node.

The [revised index](../../../scripts/pbqp_suffix.hpp) includes the exact
interaction between the two lowest-volume groups in that dynamic
program. For each stage and remaining volume it stores only feasible
choices, ordered by adjusted unary cost plus the matching suffix bound.
When the prefix and this bound exceed the best cost, all later choices
are excluded. Interactions with assigned groups add nonnegative costs.
The two-group interaction is used to tighten the bound and charged
only once to the score. Ties are retained. Each worker owns a complete
budget search, with a dynamic schedule of four budgets per chunk.

## Observations

| Checkpoint | Choices | Budgets | Tuples after filtering | Branches checked | 1 thread, ms | 4 threads, ms |
|---|---:|---:|---:|---:|---:|---:|
| TAESD3 | 2 | 382 | 12800 | 5168 | 0.099 | 0.085 |
| TAESD3 | 3 | 763 | 5606400 | 89455 | 1.083 | 0.781 |
| TAEF1 | 2 | 382 | 26624 | 7746 | 0.116 | 0.093 |
| TAEF1 | 3 | 763 | 4528800 | 92549 | 1.082 | 0.750 |
| TAEQI2_1 | 2 | 112 | 24752 | 3355 | 0.074 | 0.065 |
| TAEQI2_1 | 3 | 223 | 3790800 | 117540 | 1.096 | 0.696 |
| TAESANA | 2 | 1552 | 867368832 | 2048206 | 11.119 | 4.755 |
| TAESANA | 3 | 3103 | 12933121119996 | 237639817 | 1124.387 | 550.051 |

Branches include internal candidate inspections and the first rejected
bound in each ordered list. They are distinct from complete plans.
Both runs used hosted AMD EPYC 9V45 machines, GCC with OpenMP, one
warm-up and randomized one/four-thread pairs, 15 rounds for the
30-site graphs and three for TAESANA. These are medians, including
domain filtering, table construction, bound indexing and search.
Model evaluation, I/O and verification are excluded.

[Initial](initial/) and [indexed](indexed/) runs produced identical costs
and choices at every budget in the seven cases completed by both.
For binary TAESANA the earlier solver checked 201,505,596 volume-feasible
branches. For ternary TAESANA it exceeded the 75 s limit on the complete
series including warm-ups. This is not a per-solve lower bound.
Do not divide that timeout by the revised median to claim speedup.

## Verification and replay

[Code and checks](../../../scripts/pbqp_groups.py) ·
[Parallel driver](../../../scripts/pbqp_groups.cpp) ·
[Workflow](../../../.github/workflows/pavt-groups.yml).
All measured plans are rescored in the original site objective and
checked for exact volume. All worker counts must return identical
plans. For each model and width set, two induced subproblems (12 binary
or eight ternary sites) with the exterior fixed to A8 also undergo
unfiltered enumeration. This is separate from exhaustive verification
of the original two binary decoders. No exhaustive 3^48 scan is implied.

- [Initial run 52113762883](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52113762883),
  revision `2d9f26e7d8e22ca51c85b0b93f5890c4184398bc`.
- [Revised run 52114208908](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52114208908),
  revision `e8ae9bb494376f3de4160c25b49354deab1f6121`.
