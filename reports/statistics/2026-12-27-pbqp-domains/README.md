# Which precision choices can be removed before forming the tables?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Earlier shared-bound control](../2026-12-27-pbqp-frontier/README.md) ·
[TAESD and TAESDXL inputs](../2026-12-27-pbqp-anchor/README.md) ·
[Held-out quality control](../2026-12-27-pbqp-kodak/README.md)

**Decision.** On these two instances a proof that a same-resolution
exchange always improves the objective removes most of the domain.
It is then faster to visit every surviving tuple and update its
volume entry than to construct an index of all count partitions.
This changes the cost of computing the same exact plans. No improvement
to decoded images, runtime or device throughput is attributed to it.

## Safe deletion rule

Let x_i indicate A4 instead of A8. For unary costs u and symmetric
pair coefficients w counted once per unordered pair, consider switching
a selected i off and an unselected j on. Require equal volume weights.
The exact cost change is

```text
u_j - u_i + sum(t outside {i,j}) (w_jt - w_it) x_t .
```

Replacing each summand by its positive part at x_t = 1 gives an upper
bound U valid for every context. For U < 0, reject any mask containing
i without j. Compile this implication as a required bit. For each mask,
combine the requirements of its lowest set bit and the remaining mask.
In the conditional variant use actual local bits in the sum and take the
worst case only over other groups. Ties are retained. For any rejected
plan there is a strictly cheaper plan of identical volume. Consequently
no minimizer can contain the rejected mask, even if its replacement is
itself rejected. This argument uses the rounded integer model only.

## Experiment

[Control build](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52111125294)
at `946e9daef9e4d4c1029db9f663efcf4ee8543552` ·
[Direct accumulation](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52111579609)
at `a345e55c0d448712c6342927093afecc6a020259` ·
[Workflow](../../../.github/workflows/pavt-domains.yml) ·
[Reduction](../../../scripts/pbqp_domain.hpp) ·
[Solvers](../../../scripts/pbqp_domain.cpp) ·
[Statistics](../../../scripts/pbqp_domain.py).

Group widths are 9, 9, 9 and 3. Their activation counts per site have
ratio 1:4:16:64. For every timed exact run compare all 382 scores and
lexicographically first masks to a separate unpruned traversal of 2^30
assignments. The direct algorithm distributes first-two-mask pairs
statically across workers. Each worker writes a private table of minima
and masks. Merge by cost then by the original mask order. No locks or
atomics are needed. Both implementations of the exchange predicate
return the same survivors.

| Decoder | Rule | Domain sizes | Pair entries | Tuples |
|---|---|---|---:|---:|
| Both | None | 512, 512, 512, 8 | 798720 | 1073741824 |
| TAESD | Unconditional | 40, 18, 11, 4 | 1634 | 31680 |
| TAESD | Conditional | 23, 16, 11, 4 | 997 | 16192 |
| TAESDXL | Unconditional | 26, 24, 10, 4 | 1364 | 24960 |
| TAESDXL | Conditional | 19, 18, 10, 4 | 900 | 13680 |

## Full-curve solver time

One warm-up and 31 shuffled rounds, median microseconds, including
filtering, table construction, indexing when used, search and restoring
the original masks. Excludes model profiling, coefficient extraction,
file I/O, the verification traversal and result checks. These are tiny
hot CPU jobs. Ratios compare paired trials within one runner.

| Second run, method | TAESD 1 thread | 4 threads | TAESDXL 1 thread | 4 threads |
|---|---:|---:|---:|---:|
| Full tables, exact shared bounds | 5039.8 | 3393.0 | 7493.7 | 6219.3 |
| Unconditional, exact shared bounds | 459.7 | 350.8 | 404.4 | 333.4 |
| Conditional, exact without descent | 394.5 | 354.4 | 384.1 | 354.9 |
| Conditional, screened local descent | 361.2 | 317.9 | 345.3 | 324.6 |
| Unconditional, direct exact | 163.3 | 94.8 | 139.7 | 88.3 |
| Conditional, direct exact | 128.3 | 94.1 | 119.3 | 92.2 |

The first run isolated filtering at four threads with the indexed exact
solver held fixed. Paired speedups were 10.54 and 10.48. The second run
adds a stronger control. With the conditional filter and four threads,
direct traversal versus the indexed exact variant without descent gives
3.77 [3.67, 3.82] and 3.90 [3.76, 4.08]. This comparison also includes the
bit implementation of the predicate. Against filtered local descent the
ratios are 3.34 and 3.53. The latter heuristic misses six minima on TAESD
and none on TAESDXL. Using four threads instead of one for unconditional
direct traversal gives 1.72 [1.67, 1.76] and 1.57 [1.50, 1.65].
Intervals resample 31 paired ratios 5000 times and use the 2.5th and
97.5th percentiles of the median. Wide full-table intervals on the
second runner make those exact ratios less informative.

This is a solver-family comparison on two development inputs. Gains
depend on the dominance relations. If none hold, the direct path can
still require all 2^30 assignments. It is not a generally faster policy.

[First run](filter/) · [Second run](direct/). Each directory includes
the CPU, compiler, per-round phase times, orders, sizes, counts, complete
optimal plans and bootstrap results.
