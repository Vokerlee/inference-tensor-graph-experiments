# Exact search when each kernel position has nine candidate vectors

[Decision and archived inputs](../2026-12-27-pbqp-rotations/README.md) ·
[Origin of the nine orders](../2026-12-27-pbqp-order/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Why try another bound?

One 64-channel decoder layer has 64 independent rows. Each row has
nine positions, each with a choice among nine vectors, giving as many
as 387,420,489 combinations. Use the same signed integer unary and
pair costs, the same nine whole candidates and the same nine-start
descent incumbent. Retain the incumbent on an equal score. If it can
be beaten, select the first optimum in lexicographic traversal order.

### What if only pair cost tables are available?

The [table replay](https://github.com/Vokerlee/tensor-inference-experiments/blob/05b4ad3cf544c1004f432bec502b4ef2961179d5/.github/workflows/pavt-agreement.yml)
has 99 rows per decoder. This includes one predetermined row per
layer on each of three calibration trajectories. Each row is a real
integer table captured before designing the following comparisons.
We include forming all bounds, but exclude the original fitting step.

- **Project** moves the minimum of each row and column of a pair
  table into its endpoints. Remaining interactions are nonnegative.
- **Balance** first performs six iterations of integer message
  averaging. Move half the difference between the conditional edge
  minimum and the corresponding unary, rounding toward zero. Add to
  the unary and subtract from the edge. Then apply Project.
- **Split** partitions nine positions into triples A, B and C. Write the
  cost as h(a,b) + f(a,c) + g(b,c). Put all A,B terms in h. Split
  every C-only cost total between f and g into two integers differing
  by at most one. For each of the 729² assignments of A,B, bound the
  suffix by minimizing f and g separately. If the bound could win,
  require the first C label to agree, then the second, then the last.
  This exhausts every suffix still capable of beating the incumbent.
- **Centered** moves a price depending only on c from g to f so the
  two terms are as equal as possible at the incumbent a,b. The price
  cancels when both terms choose the same c.

Median milliseconds per 99 rows after one warm-up and seven shuffled
rounds. TAESD3 ran on Xeon 8370C and TAEF1 on EPYC 9V45. These
are throughput tests on a sample of saved graphs. A live fit must
advance layer by layer and has only 64 rows available at a time.

| Method | Threads | TAESD3 | TAEF1 |
|---|---:|---:|---:|
| Project | 4 | 4823.0 | 2393.3 |
| Balance | 4 | 4276.9 | 1970.0 |
| Split | 4 | 2709.9 | 1343.6 |
| Centered | 4 | 2711.9 | 1409.4 |
| Centered | 1 | 6026.3 | 3387.1 |

All 198 assignments matched. Split was 1.79 times as fast as
Project in paired medians on both hosts. Repricing did not help.
The counters for projection count visited prefixes, whereas each
split counter is one plus the number of six-label prefixes that
passed the first bound. They are not comparable operation counts.

For the first, middle and last sampled rows on each exact trajectory,
OR-Tools CP-SAT received a separate formulation with one-hot labels
and edge marginal constraints. With one worker and five seconds per
row all six jobs found feasible incumbents. None certified an optimum.
We make no CP-SAT speedup claim.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52152490896) ·
[Study](../../../scripts/pbqp_agreement.py) ·
[TAESD3](taesd3/replay.json) and [TAEF1](taef1/replay.json).

### When the original weight vectors are available

For a fixed output channel let dᵢ(a) be the change from using
label a at position i. Label zero is the unchanged block. There
are only 9 × 8 potentially nonzero changes. The loss of any
combination is quadratic in their indicators. The same-position
inner products of two different alternatives are irrelevant to
every discrete assignment, because that position takes at most one
label. The physical patch matrix supplies these missing terms for
constructing a bound. We never modify the target objective.

Use D to stack the 72 nonzero-label changes by row, H for the
normalized patch Gram matrix and f for the half-gradient at label
zero. Factor 10¹²(DHDᵀ + λI) as UUᵀ with upper triangular U.
Here λ is 10⁻⁸ times the largest diagonal entry of DHDᵀ with a
floor of 10⁻¹⁸. Solve Uq = 10¹² Df. The diagonal addition prevents
duplicate proposals from making the construction singular.

Multiply U and q by the same positive power of two and round them
to integer vectors vᵢ(a) and p respectively. Set vᵢ(0) = 0. Denote
the square of the multiplier by s. For original integer unary and
edge terms u and C, define the following integer remainders.

    rᵢ(a)     = s uᵢ(a) − 2 pᵀvᵢ(a) − ‖vᵢ(a)‖²
    rᵢⱼ(a,b)  = s Cᵢⱼ(a,b) − 2 vᵢ(a)ᵀvⱼ(b)

For any feasible labels x, expanding the norm proves

    s E(x) = ‖p + Σᵢ vᵢ(xᵢ)‖² − ‖p‖² + Σᵢ rᵢ(xᵢ) + Σᵢ<ⱼ rᵢⱼ(xᵢ,xⱼ).

The identity holds even for an inaccurate factorization or rounded
guide. Subtract the minimum from each remainder table and add all
these minima to the constant −‖p‖². The adjusted terms are
nonnegative. Due to triangular support, once the first k positions
are assigned, no later label can affect the first 8k components of
the sum vector. Keep these squared components and every adjusted
term with all endpoints fixed. Ignoring the other nonnegative terms
gives a lower bound. It increases along a path and equals s E at a
leaf. Pruning when the bound reaches the incumbent is valid for the
specified tie rule.

Labels with identical unary cost and identical incident costs for
every neighbor label can share a representative. Keep the first
one during search. The initial solutions still consider every
original label, including aliases.

The solver checks the support, caps the absolute value of each
guide entry at 5,000,000 and limits each scaled table entry to 10¹⁵.
A squared sum of ten such 72-component vectors is bounded by
1.8 × 10¹⁷. The 45 shifted remainders and their minima also fit
signed 64-bit arithmetic. Safety follows from the integer checks,
not the numerical accuracy of the Cholesky implementation.

### Paired full-layer check

Run both exact methods for each layer on the current calibration
trajectory. Randomize method order per layer. Compare all integer
objectives and labels before passing the selected layer to the next
one. Each method uses four workers. Sum the 33 observations per
method on this single traversal. Guide computation is part of the
guided total. Neither total includes proposal generation or the
common PBQP table calculation.

| Decoder / CPU | Project s | Guided s | Of which guide s | Ratio | Prefixes before → after |
|---|---:|---:|---:|---:|---:|
| TAESD3 / Xeon 6975P-C | 63.831 | 3.311 | 0.389 | 19.28 | 5,928,897,918 → 181,623,375 |
| TAEF1 / EPYC 7763 | 83.989 | 2.770 | 0.602 | 30.32 | 5,541,490,807 → 89,797,604 |

All 4,224 assignments agreed, including ties. Both counters count
evaluated recursion prefixes. Their processing costs differ.
The TAESD3 file matched the earlier rotation study. The TAEF1 file
on AMD differed from the earlier Intel export. Do not assign the
earlier quality measurements to this file. Proposing rotated codes
alone took another 9.30 and 12.03 seconds. An end-to-end speedup
cannot be obtained by applying the ratios above to the whole fit.

The sample archives store the checked original 2,997 costs, decisions
and counts in the [same layout](../2026-12-27-pbqp-rotations/README.md)
and one integer embedding per sampled row. The guide stores s, p,
then the 72 rows of the triangular factor in position-major order.
The scale s is already squared. The checks depend on this integer
representation and the original costs alone.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52153446175) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/243f3062099dbd5d21ffa879200e5695df13d7a3/.github/workflows/pavt-squares.yml) ·
[Bound](../../../scripts/pbqp_recombine.cpp) · [Guide construction](../../../scripts/pbqp_squares.py) ·
[TAESD3 timings](taesd3/squares.json) and [input](taesd3/sample.npz) ·
[TAEF1 timings](taef1/squares.json) and [input](taef1/sample.npz).
