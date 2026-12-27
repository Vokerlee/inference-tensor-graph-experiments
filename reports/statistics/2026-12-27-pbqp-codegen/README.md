# Which register changes alter the hot loop?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Prior fixed-graph certificates](../2026-12-27-pbqp-registers/README.md) ·
[LLVM changes](https://github.com/Vokerlee/llvm-project-experiments/pull/3) ·
[Compiler build](https://github.com/Vokerlee/llvm-project-experiments/actions/runs/52111246225)

**Decision.** The exchanges can improve recorded graph costs, yet many
edits leave the repeated dot product unchanged in its number of spill
sites. Inspect the instruction ordering *before* allocating registers
when the loop needs more vector registers than the target supplies.

## Compiled exchanges

[Experiment](../../../scripts/pbqp_codegen.py) ·
[Workflow](../../../.github/workflows/pavt-codegen.yml) ·
[Run 52114820939](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52114820939),
revision `74a0c095042ca3caedd49a3b07957a1cf8520572`. Compiler source
`e1d159262f2dcbcb44deb34de19cf9d7dabe5759` on the LLVM experiment branch.
The tested merge build `f478d88b2d7a7c56bcb53e8c6904d087c9e97b63`
has the same source tree. Rebuild and supply the artifact ID, SHA256
and revision when the hosted artifact expires.

Use all 65 generated FP32 broadcast minmax C microkernels in three
families at the pinned XNNPACK revision. FMA3 was used to develop
the exchanges. AVX and AVX512F are transfer tests. Target CPUs for
code generation are Haswell, Sandy Bridge and Skylake AVX-512, respectively.
All three runners supported execution. Clang 18 produces the input IR.
LLVM 24 development tools verify the generated machine instructions.
Compare native Greedy, native PBQP, chains alone, shared blockers alone
and combined edits. A chain propagates a cheaper register request.
The compiled star rule needs **two** compatible requests for one
holder and runs only in the first round. This is narrower than
the replay neighborhood. The allocator recomputes later live ranges.

Link the generated objects and check full tiles at K=32, 128 and 512
against exactly representable floating products. All checks passed.
At each length keep 31 shuffled rounds after three warm-ups. Each
measurement includes 1000, 1000 or 250 calls, respectively. Proof
checking is separate from timing. The two smaller families include
rescoring the detailed graphs. The AVX512F run records selections
and checks movement counts, machine validity and outputs. No independent
optimality claim applies to this family. See
[AVX](avx/), [FMA3](fma3/) and [AVX512F](avx512f/) for object hashes,
assignments, timing samples, host details and all controls.

| Family and execution host | Shapes | Objects changed vs PBQP | Native rounds | Edited rounds | Accepted moves |
|---|---:|---:|---:|---:|---:|
| AVX, EPYC 9V45 | 10 | 5 | 15 | 13 | 7 |
| FMA3, EPYC 9V74 | 13 | 3 | 20 | 20 | 9 |
| AVX512F, Xeon 6975P-C | 42 | 36 | 101 | 104 | 142 |

At K=128, sum the difference of medians per call over changed objects.
Positive savings and losses are accumulated separately. One batch per
shape represents neither a runtime mix nor a model speedup. The last
column counts changed shapes where a 95% paired bootstrap interval
for the timing ratio lies wholly above or below one, respectively.
Intervals use 5000 resamples of the within-round ratios. These are
descriptive, without adjustment for multiple comparisons.

| Family | Saved, ns | Lost, ns | Faster / slower |
|---|---:|---:|---:|
| AVX | 6.4 | 0.1 | 3 / 0 |
| FMA3 | 0.4 | 0.3 | 0 / 0 |
| AVX512F | 413.7 | 105.5 | 6 / 3 |

On AVX512F the Greedy control saved 4305.3 ns and lost 1467.2 ns
relative to native PBQP at K=128. Summed medians of backend process
time including launch were 461, 589 and 803 ms for Greedy, PBQP and
combined PBQP, respectively. Claiming general superiority of the new
allocator from the favorable changes would disregard both competitors
and compile cost.

## Diagnosing the repeated work

[Schedule comparison and assembly audit](../../../scripts/pbqp_schedule.py) ·
[Run 52115455021](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52115455021),
revision `7df15cde0e26cf0358c3c20251ab674f08132678`.
The original loop parser expected a label on the annotation line.
The raw register files consequently have empty loop arrays. Use
`loops.json` in each family directory instead. The revised parser
checked the SHA256 of each original assembly before retrieving
the loop annotations. Recreate these counts from fresh assembly
using `summarize_assembly` in the current codegen script.

The combined changes alter the inner spill/reload counts in eight
AVX512F shapes and none of the AVX or FMA3 shapes. For instance, at
16 by 64 AVX512F the counts go from 40/45 to 38/43, while at 11 by 32
they go from 0/0 to 0/1. This is a static diagnostic. It cannot
establish executed memory traffic. In the 6 by 16 FMA3 loop the
three spills and six folded reloads remain. Compare stock instruction
schedulers in [schedules.json](schedules.json). At K=128 on that host,
native scheduling with PBQP takes 277 ns per call, disabling scheduling
319.5 ns, ILP minimum 349.3 ns and ILP maximum 350.2 ns.

## Change the live ranges

[Rectangle matcher](../../../scripts/pbqp_row_order.py) ·
[Compiled matched controls](../../../scripts/pbqp_row_probe.py) ·
[Run 52115750065](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52115750065),
revision `256df74417032be72363a41fa2caa139f4f8129d` · [Measurements](row.json).

For R row broadcasts and C loaded vector columns, keep R C distinct
accumulators. Under the rectangular loop model, live operand count
includes a load until the last FMA consuming it. Retaining all row
broadcasts while streaming columns has a peak of R C + R + 1.
Retaining the columns while consuming broadcasts row by row gives
R C + C + 1. Count the actual native peak before making any change.
If it exceeds 16, choose the lower modeled peak, preserving the
native order on a tie. The matcher accepts a closed read-only region
with one independent FMA per row-column pair. It checks instruction
multiplicities, use order and accumulator independence. This is an
external MIR experiment restricted to the pinned kernels.

Of 13 FMA3 shapes, six matched and one triggered: 6 by 16. The
native peak is 19 and the row peak 15. Both versions perform the same
12 FMAs. After reordering, PBQP and Greedy have no annotated spills
or reloads in this loop. With K=128, forcing a row schedule even
on the non-triggering 6 by 8 case instead gives a paired native/row
ratio of 0.943, a counterexample to unconditional reordering.

| K | Native PBQP | Row PBQP | Native Greedy | Row Greedy | Native PBQP / row PBQP [95%] |
|---:|---:|---:|---:|---:|---|
| 32 | 82.2 | 47.0 | 85.6 | 47.1 | 1.750 [1.749, 1.752] |
| 128 | 282.0 | 179.1 | 362.1 | 179.4 | 1.572 [1.571, 1.580] |
| 512 | 1133.8 | 723.2 | 1538.4 | 722.1 | 1.568 [1.566, 1.571] |

Times are median ns per full tile on EPYC 9V45, 41 randomized rounds.
The matched control restarts LLVM at the same pass boundary. Direct
compilation is reported separately because the MIR round trip can
itself affect code. The similar times of both row variants attribute
the gain to the schedule. The case motivated the matcher and should
be treated as a development example. An integrated compiler pass
requires a new comparison with no MIR round trip.
