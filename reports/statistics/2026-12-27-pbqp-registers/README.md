# Which register exchanges survive code generation?

[Applications and original CPU control](../2026-12-27-pbqp-applications/README.md) ·
[Compiler change](https://github.com/Vokerlee/llvm-project-experiments/pull/2) ·
[Run 52109837019](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52109837019)

**Decision.** Recoloring only the immediate neighbors of one spilled
value cannot recover a register by the tested greedy rule on any of the
13 kernels. Do not time identical text and call timing noise a gain.

## From native allocation to the emitted kernel

Replay all 13 f32 GEMM FMA3 broadcast C shapes matched by the
[driver](../../../scripts/pbqp_registers.py). Clang 18 produces the
input IR once per shape. The assertion-enabled LLVM 24 development
backend targets Haswell. The [build](https://github.com/Vokerlee/llvm-project-experiments/actions/runs/52106699496)
at `442b394a3dca8eb2c7c71592cb76206b5d609b55` includes the opt-in repair.
The merged source has the same tree at
`ae36693648bbc05ab1e3987a394ea3436b0b0bff`. The
[experiment](../../../scripts/pbqp_repair.py) at
`27cc907d077e6d7cba5f2d69957e877b33f62b1d` runs LLVM Greedy and
PBQP plus PBQP with caps of 1, 2 and 8 changed values per repair.
A cap of one allows only a free register, two allows moving one blocker.
No previously assigned value may spill. All tested edge costs are zero
or positive infinity. Finite preferences are per vertex.

For each pass over the compiler graph, the [checker](../../../scripts/pbqp_trace.py)
recomputes legality and the objective before and after the edit from
the original graph dump. The traced and untraced PBQP assembly agree.
The compiler verifies machine instructions. Execute each linked kernel
against a floating reference with exactly representable inputs and sums.
All outputs agree. The IR, assembly and graph hashes, assignments, phase
times and correctness checks refer to the same set of functions.

## Why the first repair stops

| Quantity | Observed |
|---|---:|
| Allocation rounds over 13 functions | 20 |
| Vertices / edges over those rounds | 1,286 / 9,177 |
| Entries across all matrices / after within-round pooling | 2,106,494 / 49,980 |
| Initial degrees 0 / 1 / 2 / higher | 77 / 32 / 24 / 1,153 |
| Minimum-degree elimination counts 0 / 1 / 2 / remaining | 92 / 21 / 27 / 1,146 |
| Spill alternatives with 0 / 1 / 2 / at least 3 blockers | 0 / 488 / 3 / 27 |
| Attempted / accepted alternative placements per cap | 518 / 0 |

Counts of equal matrix entries are storage opportunities, not a byte
or speed ratio. LLVM already pools costs. Degree counts refer to a
separate fill-in experiment, not LLVM's native reduction sequence.
A single blocking neighbor usually exists, but it may have no free
register itself. All three caps emitted unchanged PBQP assembly.

## Measured effects of choosing the native allocator

Compare median elapsed microseconds per 1000 full-tile calls at K=128,
31 randomized rounds after three warm-ups on AMD EPYC 9V74.
Intervals are 95% percentiles of 5000 resamples of the median of paired
PBQP/Greedy ratios within one hosted run.

| Shape | Greedy | PBQP | Paired ratio [interval] |
|---|---:|---:|---|
| 6 by 16 | 488.0 | 362.3 | 0.744 [0.739, 0.750] |
| 10 by 8 | 213.0 | 218.6 | 1.026 [1.024, 1.029] |

Across all shapes, the sum of median kernel times is 2.273 ms for
Greedy and 2.163 ms for PBQP. Relative to PBQP, Greedy saves 16.756 µs
and loses 126.999 µs before cancellation. The 6 by 16 case alone
accounts for 125.746 µs of the latter. The aggregate gives each shape
one batch and represents no particular workload. Compiler process
times including launch, summed over shapes after taking one median
per shape across ten executions, are 152.2 and 156.5 ms respectively.
The graph solver, compiler and generated code have distinct costs.

[All cases](registers.json) · [Aggregates](summary.json) ·
[Build flags](config.txt) · [Tool version](version.txt).
Replay the [workflow](../../../.github/workflows/pavt-repair.yml) at the
specified revision. After artifact expiration, rebuild that compiler
tree and supply the new archive ID, SHA256 and revision. Graph dump
precision is limited by the LLVM text writer.

## Search outside the original neighborhood

[Assignment subgraphs](../../../scripts/pbqp_matching.py) first allow
the displaced holder to spill when the total cost decreases. A second
control optimizes all vertices of a greedily selected clique together.
For each seed vertex, add a neighbor in descending degree order if it
is adjacent to every vertex already selected. Remove duplicate sets.
Delete choices forbidden by the fixed exterior. For the remaining
variables, merge options connected by pairwise conflicts into labels.
Check *every* cross-variable option pair against label equality. Only
after this test does a one-to-one assignment of variables to labels
solve the restricted PBQP exactly. Spill options have private labels.

At the captured solutions, neither single swaps nor these clique
assignments reduce cost. This includes a clique of 26 vertices in
the first 10 by 8 graph. There may still be profitable exchanges
between cliques. [Details by round](assignment.json).

## Can the allocator be improved on the same objective?

For the [certificate](../../../scripts/pbqp_bounds.py), form a graph on
individual options. Connect two options when the corresponding choices
of two distinct vertices have infinite cost. For each clique K of this
new graph at most one member can be chosen. Give K a nonnegative integer
price p(K). Add that price to every member's unary cost. Sum the minimum
adjusted cost in each domain, then subtract the sum of all prices. This
is a lower bound since a legal plan pays each price at most once.
An LP proposes prices. The verifier checks clique membership and
recomputes the bound in integer arithmetic. Costs are the nonnegative
LLVM text values rounded to millionths, with entries above one million
omitted since any such choice alone exceeds the feasible cost.
Optimality here concerns this exact instance of the *printed* problem.

The relaxation using only pairs gives zero throughout. Maximal-clique
prices match LLVM in 17 of 20 rounds. The other three have room between
the bound and the native cost. Check attainability by requiring each
positive-price clique to be used once and each vertex to choose a
minimum adjusted cost. A feasible witness meeting both conditions
attains the bound. Its score and legality can be verified without
trusting the integer optimizer. [Dual certificates](bounds.json).

## Where a different exchange matters

[Candidate moves and witness construction](../../../scripts/pbqp_recolor.py) ·
[Plans and edits](recolor.json) · [Graph dumps](instances.tar.xz) ·
[Solver run 52110910822](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52110910822)
at `57ae9f3a5427a99ce36b42e3237b3c8c92289e4d`. All 20 baseline graph
hashes and selections match the earlier compiler run. Reuse its
[original assignments](registers.json). No cross-run timing ratios.

A chain starts from a cheaper register at one vertex. Each conflicting
neighbor must take the released register, identified by its conflict
entry rather than a local option number. Continue through the component
or abandon the proposal if the replacement is ambiguous or infeasible.
The star move considers one displaced holder and one or two spilled
requesters with that sole blocker. A joint assignment must be legal.
At each step retain the best strict improvement, stopping at a fixed
point. This is post hoc graph replay. The combined rule uses both
proposal sets and no information from the LP or the certificate.

| Shape and zero-based round | LLVM | Chain | Star | Combined | Verified minimum |
|---|---:|---:|---:|---:|---:|
| 10 by 8, 2 | 9 | 5 | 9 | 5 | 5 |
| 6 by 16, 0 | 118.67805 | 118.67805 | 101.37988 | 99.37988 | 98.97268 |
| 8 by 8, 1 | 15 | 5 | 15 | 5 | 5 |

The remaining 17 instances are optimal before the moves. On 6 by 16
two displacements remove two spills, followed by two register chains.
The remaining gap is 0.40720. These are isolated compiler rounds.
Updating an early round changes the later live ranges, so these numbers
cannot predict the execution time of recompiled code. This is a
development set used to derive the rules, not a held-out evaluation.

The [independent checker](../../../scripts/pbqp_verify.py) needs Python
with assertions enabled and no third-party solver. It rechecks original
hashes, hard conflicts, each improving edit, positive prices and the
joint primal and dual certificates on the archived text.

```sh
python3 -B scripts/pbqp_verify.py reports/statistics/2026-12-27-pbqp-registers
```
