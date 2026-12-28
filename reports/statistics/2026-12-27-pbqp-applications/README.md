# Parallel PBQP search in image decoders and compilers

[Experiment map](../../comparisons.md) · [Limits](../../limitations-and-negative-results.md)

[Fit a file and run the standalone reader](../2026-12-27-pbqp-reader/README.md)

## Current conclusion

The exact solver is faster than the original exact controls at
identical file contents. Local search can be cheaper and produce
better final images. Read the [third](../2026-12-27-pbqp-third/README.md)
and [fourth](../2026-12-27-pbqp-domain/README.md) shards together.
The sign of the image advantage changed across fits. The primary
claim is about preparation cost at a fixed mathematical objective.
For deployment start with [eight unlabeled inputs](../2026-12-27-pbqp-prospective/README.md).
The selected file beat a photo-calibrated baseline on 120 new images,
but the added exact candidates were not needed for this decision.

[Ordering and prefix evaluation](../2026-12-28-pbqp-geometry/README.md)
compares five pilots on identical saved graphs, including unsuccessful
recentering and work donation. It separates setup and exact traversal.

[Complete writer comparisons](../2026-12-28-pbqp-export/README.md)
check the two parallel stages separately from vertex order. Each comparison
requires matching graph tables, assignments and file contents.

## Recheck the headline results

From the experiment repository root, run
`python3 -B scripts/pbqp_check_results.py` with Python 3.10 or later.
This [independent summary](../../../scripts/pbqp_check_results.py) reads
only the archived JSON. It recomputes the channel counts, paired timings,
codebook comparisons and deployment choice without packages or model
downloads. It checks consistency of the records. Use the individual
reports below for instructions to repeat enumeration, fitting and inference.

## Read this before adding cases

Start with the decision and the evidence boundary. The reports below
retain the input selection, scripts, negative controls and raw results.
The solver's objective, the time to find its minimum and the behavior
of a deployed plan are separate claims.

| Decision | Strongest evidence | Limitation |
|---|---|---|
| Does selection help on new images? | [Choose on eight inputs and test on 120](../2026-12-27-pbqp-prospective/README.md) | Pair descent on generator crops gave 5.55% lower MSE than photo-calibrated pairs. Exact candidates did not change the choice. The selected file was 2.81% above the best test MSE. |
| Can the file be chosen without paired images? | [Replay eight-input selection](../2026-12-27-pbqp-choice/README.md) | Selecting by disagreement with FP32 can miss the best file. On the same 125 images the exact versus pair ranking reverses between two hosts. |
| Can the fitting backend change the decision? | [Replay the same six files on both samples](../2026-12-27-pbqp-backend/README.md) | Toggling oneDNN only while fitting reversed the two local methods on both samples. Exact won in all four cells on this host. |
| Does the image gain transfer? | [Fourth shard and two calibration sources](../2026-12-27-pbqp-domain/README.md) | No. Exact selection lost to two-position descent for both sources. Using generator crops helped each of the three methods on this test. |
| Can intermediate uphill moves rescue descent? | [Measured paths](../2026-12-27-pbqp-escape/README.md) | Two-site moves reduce the barrier in all nine cases. Forced restarts recover just two more minima. |
| Why optimize more than two decisions at once? | [Nine real counterexamples](../2026-12-27-pbqp-distance/README.md) | Pairwise descent matched 217 of 226 minima. In one TAEF1 row every better assignment changed eight of nine positions. |
| Is a stronger local method sufficient? | [Two-site changes and eight refits](../2026-12-27-pbqp-challengers/README.md) | Pair moves recover much of the gain. Exact search improved MSE by another 3.65% on a reused shard. The interval over new calibration sets versus single moves includes zero. |
| What do exact combinations buy on new images? | [Third shard](../2026-12-27-pbqp-third/README.md) | 6.37% lower MSE than nine-start descent on one TAEF1 fit. Larger per-position INT4 wins on error. Host and calibration can change the stored codes. |
| Where should CPU parallelism go? | [Independent traversal orders](../2026-12-27-pbqp-parallel/README.md) | Concurrent orders beat parallel rows by 1.17× and 1.23× for the complete file with identical decisions. |
| Does pruning dominated choices close the gap? | [Reduced split control](../2026-12-27-pbqp-reductions/README.md) | Elimination helps. Residual fitting was 3.34–3.98× faster on two different hosts with variable-domain loops. Keep the original fixed-loop comparison. |
| How much time can the writer save? | [Repeated full exports](../2026-12-27-pbqp-repeated/README.md) | 2.21–2.23× against split and 3.46–3.47× against projection with identical files. Descent alone is faster with different files. |
| Does the choice survive refitting? | [Eight calibration sets](../2026-12-27-pbqp-stability/README.md) | Joint selection beat uniform codes on every fit. Despite 264 local improvements, the full file beat descent on mean image error in just one fit. |
| Does the gain survive a second complete shard? | [250 new previews](../2026-12-27-pbqp-confirmation/README.md) | Joint switching reduced published-image MSE by 2.77% against independent switches. Channel selection remains competitive. Exact upgrades did not establish a gain over greedy. |
| Did the search reach the true minimum? | [Independent full enumeration](../2026-12-27-pbqp-census/README.md) | 264 archived rows, 226 distinct tables, all costs verified. Nine-start descent already reached the optimum on 196 distinct tables. |
| What changes the cost of exact search? | [Integer residual bound](../2026-12-27-pbqp-squares/README.md) | 19.28× and 30.32× relative to projection on 4,224 matching row decisions, including guide construction. Excludes proposals and inference. |
| Does the preferred file transfer? | [Two complete decoders](../2026-12-27-pbqp-portability/README.md) | Joint switches beat per-channel INT4 on source MSE with 18.41% fewer bytes. TAESD3 favored two slots on photos and INT4 on FP32 fidelity. |
| Where should reclaimed scale bytes go? | [Bit allocation](../2026-12-27-pbqp-metadata/README.md) | Joint upgrades reduced image error by 8.36% against unary ranking on 82 unused FLUX inputs. Only 3 of 33 layers spent the full allowance. |
| Does selecting a dictionary help? | [Nine-tap decisions](../2026-12-27-pbqp-taps/README.md) | 5.92% lower image error than the best fixed code on 96 unused FLUX inputs. The interval against channel selection crosses zero. |
| Which fixed file preserves a generated preview? | [FLUX.1-schnell transfer](../2026-12-27-pbqp-generated/README.md) | Mixed feedback wins against both equal-size controls. The original FP32 TAEF1 still has lower error. |
| Can fitting time be reduced after search is cheap? | [Matched batching](../2026-12-27-pbqp-batching/README.md) | 1.09–1.45× full export versus batched patches. Two workers beat four on one host. |
| Can a complete weight file fit in 512 KiB? | [Standalone decoder](../2026-12-27-pbqp-packet/README.md) | 524,108 bytes with lower source error than both same-size formats on two models. The runtime requires additional memory. |
| Can the remaining codes compensate for a decision? | [Forward feedback](../2026-12-27-pbqp-feedback/README.md) | Better FP32 fidelity against scalar and sparse feedback. Sparse wins on TAESD3 source error. |
| Which four-weight representation to store? | [Fixed 12-bit comparison](../2026-12-27-pbqp-quartet/README.md) | Lower deviation from floating-point decoders at equal bytes. Not a general gain over dense four-bit weights. |
| How fast can a mixed feedback pass run? | [Irreversible residuals](../2026-12-27-pbqp-tree/README.md) | Same files, 8.18–10.12× versus exhaustive search. Calibration and inference are separate. |
| Which search work can be removed? | [Conditional integer updates](../2026-12-27-pbqp-prefix/README.md) and [storage profiles](../2026-12-27-pbqp-profiles/README.md) | One method preserves a local minimum. The other solves a fitted integer problem exactly. Neither result times inference. |
| Which choices matter for the final output? | [Fixed-family and independent controls](../2026-12-27-pbqp-coupling/README.md) and [activation replay](../2026-12-27-pbqp-uniform/README.md) | Single sweeps can fail. The additive activation predictor beat the fitted joint objective at a matched volume. |
| Does packing translate into lower latency? | [Full decoder timings](../2026-12-27-pbqp-runtime/README.md) | The answer depends on the CPU path and the control. Compare plans on the same host only. |
| Which changes reach machine code? | [Compiled schedule](../2026-12-27-pbqp-deploy/README.md) | A change before register allocation affected one of 13 FMA3 shapes. The effect also appeared with Greedy. |

## Filter compression

Start with the matched code comparison. Trace backward to distinguish
a choice of positions from a joint choice of positions and integers.

- [Complete file](../2026-12-27-pbqp-packet/README.md) — a fresh reader, all 35 convolutions, file bytes and both image error references.
- [Native photographs](../2026-12-27-pbqp-native-size/README.md) — a second corpus, fixed packets at two sizes and a large individual loss.
- [Batched patches](../2026-12-27-pbqp-batching/README.md) — a stronger control and complete one-, two- and four-thread fits.
- [What the guide contributes](../2026-12-27-pbqp-guides/README.md) — a coarse uncorrected search lost 25 of 66 optima. The integer remainders recovered every stored answer.
- [Recombine feedback orders](../2026-12-27-pbqp-rotations/README.md) — the same decoder format gives lower TAEF1 error than all nine intact starts, with costly exact search. TAESD3 does not show the same benefit.
- [Binary component search](../2026-12-27-pbqp-components/README.md) — marginal exclusions and the count check agree with all 38,016 archived decisions after rounding.
- [Physical position and order](../2026-12-27-pbqp-order/README.md) — the peak moved with the last tap in all 18 order and model combinations. The archived quadratics are available for replay.
- [Transfer and INT4](../2026-12-27-pbqp-portability/README.md) — a larger dense file, sequential marginal updates and two different reconstruction targets.
- [Reclaiming scale bytes](../2026-12-27-pbqp-metadata/README.md) — a fixed-size decoder can spend up to 92 four-bit upgrades per convolution.
- [Tap selection](../2026-12-27-pbqp-taps/README.md) — a sign bit selects one of two codebooks. Compare fixed, row, separate and joint decisions.
- [Alphabet controls](../2026-12-27-pbqp-alphabet/README.md) — a wider two-slot code closes part of the gap. A shared magnitude budget is competitive with the mixed code.
- [Generated outputs](../2026-12-27-pbqp-generated/README.md) — 64 FLUX.1-schnell latents without calibration on generated images.
- [Graph construction](../2026-12-27-pbqp-moments/README.md) — 13 displacement products with border corrections shorten whole-file preparation at identical output bytes.
- [Complete export and reader](../2026-12-27-pbqp-direct/README.md) — a runnable command, identical file checks and a small overall gain despite faster code selection.
- [Triangular search](../2026-12-27-pbqp-tree/README.md) — matched four-coordinate decisions, two CPU families and separate process overhead.
- [Continuous suffix and discrete refinement](../2026-12-27-pbqp-feedback/README.md) — a single forward pass is a strong alternative to six sweeps. Reference choice changes the ranking.
- [Exact scale expansion](../2026-12-27-pbqp-grid/README.md) — a single compact file with a second execution path for standard byte convolutions.
- [Targets and bias](../2026-12-27-pbqp-target/README.md) — local reconstruction, residual compensation and analytic bias elimination.
- [Mixed 12-bit codes](../2026-12-27-pbqp-quartet/README.md) — joint integer positions and values on two test decoders.
- [Conditional timing and arithmetic](../2026-12-27-pbqp-prefix/README.md) — matched parallel search and cross-run drift.
- [Which choices matter?](../2026-12-27-pbqp-coupling/README.md) — fixed families, independent updates and a one-sweep failure.
- [Executing 12-bit plans](../2026-12-27-pbqp-runtime/README.md) — byte products, unpacking, CPU latency and the oneDNN control.

### How the filter formulation developed

- [Two-of-four masks](../2026-12-27-pbqp-prune/README.md) — explicit and signed graphs, test images and worker placement.
- [Residual branches](../2026-12-27-pbqp-mask-flow/README.md) — joint moves and correction across 30 convolutions.
- [Rounded weights and activations](../2026-12-27-pbqp-joint/README.md) — 2:4 mask selection at fixed packed size.

## Activation precision

Each input is represented once in the encoded volume. The objective
approximates end-to-end output error. Use the independent check for
optimality and decoder replay for actual fidelity.

- [Profile search](../2026-12-27-pbqp-profiles/README.md) — solving from scratch with a relaxed graph and exact mask recovery.
- [One requested budget](../2026-12-27-pbqp-single/README.md) — construction cost and an external optimizer on the same domains.
- [Complete checks](../2026-12-27-pbqp-envelope/README.md) — independent fixed-volume bounds and injected errors.
- [Uniform payload](../2026-12-27-pbqp-uniform/README.md) — held-out error against unary allocation and independent decision checks.
- [Local calibration](../2026-12-27-pbqp-replacements/README.md) — testing the gain over measured trials.

### From local edits to a complete budget curve

- [New activation reference](../2026-12-27-pbqp-anchor/README.md) — a second input sample rules out a consistent gain over independent selection.
- [Resolution budgets](../2026-12-27-pbqp-stages/README.md) — a larger choice set helps, but the strongest simple control still matters.
- [Shared volume frontier](../2026-12-27-pbqp-frontier/README.md) — certification across all budgets with matched heuristic screening.
- [Kodak transfer](../2026-12-27-pbqp-kodak/README.md) — a global budget helps at two-thirds A4. The additive control survives.
- [Safe precision exchanges](../2026-12-27-pbqp-domains/README.md) — a budget-preserving filter changes the preferred parallel algorithm.
- [Independent CP-SAT test](../2026-12-27-pbqp-sat/README.md) — the same implications also reduce branching without grouping.
- [Multi-level allocations](../2026-12-27-pbqp-groups/README.md) — a third width and a six-group graph require a stronger bound.

### Device costs and a different output boundary

- [CUDA work and transfer sizes](../2026-12-27-pbqp-dispatch/README.md) — a host-only exclusion test and compiled device benchmark.
- [Linear readout](../2026-12-27-pbqp-channels/README.md) — a held-out reversal remains even for exact convolution error.

## Compiler decisions

These three reports distinguish the fixed graph from the compiler
pass that creates it. No CUDA execution or historical register dataset
enters these comparisons.

- [Register allocation](../2026-12-27-pbqp-registers/README.md) — checked optima for all 20 LLVM rounds and the limits of local moves.
- [Compiled allocations](../2026-12-27-pbqp-codegen/README.md) — post-solve moves and pressure before allocation.
- [Integrated schedule](../2026-12-27-pbqp-deploy/README.md) — a direct LLVM change, assembly and full decoder controls.

## Initial controls

| Question | Evidence | What changes the decision |
|---|---|---|
| Should a compiler always select PBQP? | [Kernel timings](registers.json) | Different full tiles favor different allocators. Inspect actual hot instructions before inferring cost from spill sites. |
| Should layout vary across stages? | [Layout profiles and samples](layout.json) | A fixed channels-last decoder matches the timing of the optimized chain within 1% in this run. |
| Does minimizing predicted RGB distortion suffice? | [Single changes and measured outputs](../2026-12-27-pbqp-decoder/README.md) | No. Require a check on the actual decoder before accepting a new plan. |

## X86 register allocation

[Replay program](../../../scripts/pbqp_registers.py) · [Environment and inputs](../../../.github/workflows/pavt-registers.yml) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52101208481).

We compare two built-in allocators on all 13 FP32 minmax FMA3 broadcast C
kernels in [XNNPACK](https://github.com/google/XNNPACK/tree/6323538cd8ac1e27dc3436eb1e4aa829ffe32525/src/f32-gemm/gen).
No hand assembly, solver substitution, timing-based sampling or per-case
compiler tuning. Clang 18.1.3 produces one IR file per kernel.
LLVM 18.1.3 llc targets Haswell at O3. Test one full tile per function,
K=128, with integer-valued FP32 arrays and a bias row. All outputs match
the reference exactly on this test. Only inputs for the correctness
check are generated. Workload code comes from the repository.

On AMD EPYC 9V74, sample both allocators in randomized order within
each round. Discard three initial rounds, record 21 batches of 1,000
calls through a compiled loop, and compare medians. The code counts
assembly annotations over the whole function. The full-tile path
need not execute every spill or reload. For 6 by 16, Greedy and PBQP
respectively use 23 and 35 static reload sites, yet the medians are
524,547 and 389,887 ns per batch. For 10 by 8 the times are 225,163
and 250,341 ns. The effect reverses. No speed claim about the solver,
compiler, a whole model or other processors follows.

## Layout selection

[ResMLP-12](../2026-12-27-pbqp-axis/README.md) alternates multiplication axes. A mixed plan at 16.20 ms retained five FP32 products. The separate method recovered every joint plan. Treat this as a precision trade-off, not a speedup over that method.

[MobileNetV2 with dynamic precision](../2026-12-27-pbqp-mobile/README.md) adds real matrix kernels and residual copies. All joint plans tied the channels-last restricted optimizer, despite beating independent selection.

[Replay program](../../../scripts/pbqp_layout.py) · [Environment and inputs](../../../.github/workflows/pavt-layout.yml) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52100903576).

The decoder checkpoints and image transform come from the linked
activation study. The first of its ten test images now supplies the
profile and the other nine supply execution inputs. These are related
uses of one sample. Batch one, one PyTorch thread, FP32 CPU on Intel
Xeon Platinum 8573C. Each of 20 top-level stages has prearranged weights
and a choice of contiguous NCHW or channels-last storage. Entry and exit
use NCHW. Price materialized format changes and stage times separately
using three warmups and 21 samples per term. Compare fixed, independent,
one- and adjacent-two-stage descent, and exact dynamic programming.
Test one copy of each unique plan in shuffled order after six warmups,
with 63 paired rounds. The maximum absolute raw RGB difference from
the unmodified decoder must be at most 0.0001 for this pilot. All plans
pass, with maximum below 0.000013. This is a numerical check only.

| Decoder | NCHW | Channels last | Independent | Local and exact |
|---|---:|---:|---:|---:|
| TAESD | 69.959 | 59.909 | 59.968 | 59.611 |
| TAESDXL | 70.902 | 58.722 | 58.597 | 58.772 |

Entries are median milliseconds. Both optimizers keep only the first
stage in NCHW. The fixed channels-last path is a required control.
The estimated advantage over this control is just 83 and 98 ns.
Do not infer a scheduling benefit from a single host session.

## Replay and extension

The workflows pin all input revisions and list the commands. Run the
register script from a clean directory containing the specified XNNPACK
checkout and header. Run the layout script with the same input directory
structure as the activation workflow. Capture the host again. Times
will vary. Keep every observed shape, the exact score, the selected
options and the application result together. Test throughput and
single-problem latency separately before making a parallel speed claim.
