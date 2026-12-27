# Which decisions matter after choosing the mixed alphabet?

[Application group](../2026-12-27-pbqp-applications/README.md) ·
[Format comparison](../2026-12-27-pbqp-quartet/README.md) ·
[Matched conditional time and arithmetic](../2026-12-27-pbqp-prefix/README.md)

**Decision.** Keep the inexpensive choice of a code family from the
weight-only fit as a serious control. Most of the observed gain survives
when the family is frozen. The effect of revisiting the integers is much
larger. A single sweep can fail catastrophically on TAEF1 even when it
reduces the measured error at every layer on its actual inputs.

Use the same eight calibration images, FP16 scales, initialization,
12-bit alphabet, activation model and 200 test images as the format
comparison. Compile the C++ solver with contraction disabled. Replay four
plans, each using its own preceding outputs. All 1,920 row scores per plan
are checked against direct convolution. Each profile is a separate fit.
The point estimates differ slightly across captures.

1. Propose the best change to every quartet with all others held at
   the initializer. This is equivalent to removing interquartet terms
   from the quadratic in the **changes**. Apply the whole set to a row
   only if its true coupled score does not increase. In both models all
   1,920 simultaneous proposals were rejected. This specific independent
   rule returns the initializer. It is not a bound on all additive methods.
2. Update the linear field immediately after each quartet. Stop after
   one sweep over all 144 groups per row.
3. Allow up to six alternating sweeps but fix each family's choice at
   initialization. An alias starts dense. Sparse sites may change both
   positions, and all sites can change their values.
4. Allow up to six alternating sweeps with both families available.

| Model | Independent | One sweep | Frozen family | Free choice |
|---|---:|---:|---:|---:|
| TAESD3 | 1759.53 | 1170.94 | 979.73 | 981.33 |
| TAEF1 | 3921.61 | 261239.66 | 2795.93 | 2766.99 |

Entries are clipped MSE against the unmodified decoder times 10⁶.
Switching family reduced mean deviation by −0.16% [−0.75, 0.37]
on TAESD3 and 1.04% [0.42, 1.66] on TAEF1 with 90 and 124 wins.
The intervals use 5,000 paired image resamples. A large number of
actual switches does not establish a large gain. On TAESD3 the
free plan moved 4,799 initially dense groups outside the small range
and 35,634 initially sparse groups to more than two nonzeros. TAEF1
had 9,311 and 55,980 such switches respectively, out of 276,480 groups.

## Failure analysis

In the one-sweep TAEF1 run, mean calibration row error in convolution
24 fell from 230.8 to 47.37, but by convolution 30 it fell from
about 60,620 to 15,740. The six-sweep path ended at 0.107.
The former improvements compare against the initial code **on already
altered inputs**. They do not compare the two trajectories. Raw test
MSE reached 7708.87, so clipping obscures the extent of the failure.

An [earlier run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52127706054)
stopped on TAEF1 at the absolute row check. It emitted no plan identity
or discrepancy, so the exact failing plan and cause are unknown. We
added diagnostics and repeated without changing the 10⁻⁹ threshold.
The repeated one-sweep maximum discrepancy was 2.06×10⁻¹⁰.
All four controls passed in this run. Retain the failure as evidence
that a repeat on a new host cannot certify an earlier run.

## Replay

[Workflow](../../../.github/workflows/pavt-coupling.yml) ·
[Controls](../../../scripts/pbqp_coupling.py) ·
[Run 52128250699](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52128250699)
at `36d9345638ea61b312ecebd04cd2e69eba821ed8`.
[TAESD3](taesd3/test.json) · [TAEF1](taef1/test.json) ·
[one-sweep row diagnostics by layer](taef1/single.json).
The same directories contain layer hashes, rejection counts,
CPU and compiler details and package versions.
