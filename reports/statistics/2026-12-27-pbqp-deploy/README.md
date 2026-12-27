# Does the live-range policy survive direct compilation?

[Previous MIR experiment](../2026-12-27-pbqp-codegen/README.md) ·
[LLVM implementation](https://github.com/Vokerlee/llvm-project-experiments/blob/df1c1c81940172823439bb5b5683d7139249b946/llvm/lib/Target/X86/X86FMAOrder.h) ·
[Application index](../2026-12-27-pbqp-applications/README.md).

**Decision.** Retain this as a narrow schedule result. The LLVM
mutation removes hot-loop spills for PBQP and Greedy, so the latency
improvement cannot be attributed to changes to the PBQP solver.

## Protocol

Build LLVM from [the reviewed merge tree](https://github.com/Vokerlee/llvm-project-experiments/actions/runs/52116119765).
The test merge revision is `0335368ea552ca9ea1d76583956ace17c0d1b974`.
[PR 4](https://github.com/Vokerlee/llvm-project-experiments/pull/4)
was squashed as `df1c1c81940172823439bb5b5683d7139249b946` on
`pavt-2027-pbqp`. Both have tree `1eac4d1826bf758d939c69060c3b0fed15f04d72`.
Rebuild from the latter and pass its archive ID, digest and actual
build revision to the experiment workflow if the original artifact expires.

Compile all 13 FP32 FMA3 broadcast C shapes from the same
[XNNPACK revision](https://github.com/google/XNNPACK/tree/6323538cd8ac1e27dc3436eb1e4aa829ffe32525/src/f32-gemm/gen).
For each shape, feed the same LLVM IR to all variants. Test the default
and ordered schedules with native PBQP, Greedy and PBQP with both
chain and star moves enabled. No MIR restart or source edits are used.
The switch adds artificial dependencies between consecutive broadcast
rows in a complete rectangular FMA region. The machine verifier runs
for every assembly and object. The final latencies include no tracing.

For 12 untriggered shapes the object with the option enabled matches
the disabled object byte for byte within each allocator. All six
variants agree bit for bit in 1,992 input cases covering every legal
row and column tail at K = 1, 13, 127. A double-precision reference
and output guards check the common values and stores. The timing
driver separately checks exactly representable inputs for each timed K.

## Trigger and timing

Only the 6 by 16 shape triggered, as expected from the prior observation.
This is a development example. With six broadcasts and two vector
columns, the model counts 12 accumulators. It predicts 19 vector
values at the larger peak and 15 with row ordering. The rule inserts
ten dependencies. All loop bodies still contain 12 FMAs. Annotated
spill and reload sites fall from 3 and 6 for PBQP and from 3 and 5
for Greedy to zero in each case.

Median ns per full tile, single-thread Intel Xeon Platinum 8573C.
Ratios use paired rounds, baseline divided by ordered time for the
same allocator. Intervals are 95% percentile bootstrap intervals.

| K | PBQP | Ordered | Ratio [95%] | Greedy | Ordered | Ratio [95%] |
|---:|---:|---:|---|---:|---:|---|
| 32 | 103.27 | 75.53 | 1.366 [1.352, 1.367] | 103.99 | 75.51 | 1.376 [1.373, 1.379] |
| 128 | 370.69 | 281.96 | 1.322 [1.313, 1.341] | 461.89 | 281.91 | 1.630 [1.620, 1.644] |
| 512 | 1482.37 | 1126.78 | 1.321 [1.305, 1.326] | 1919.86 | 1115.92 | 1.711 [1.682, 1.738] |

With both PBQP moves enabled, the corresponding ratios are 1.364,
1.318 and 1.327. Three warm-up rounds precede 41 measured rounds in
random order, each with 1,000 calls at K = 32, 128 and 250 at 512.
The median wall times of full llc invocations (including startup)
are 15.48 and 15.41 ms for PBQP, 14.42 and 14.31 ms for Greedy,
15.98 and 15.85 ms with both moves, before and after the change,
respectively. These small differences do not establish compile-time
savings. Each invocation must reproduce the checked object.

## Competing implementations

This result concerns a compiled C kernel. In the corresponding
[configuration](https://github.com/google/XNNPACK/blob/6323538cd8ac1e27dc3436eb1e4aa829ffe32525/src/configs/gemm-config.c),
the library can choose handwritten 6 by 16 assembly or a different
5 by 16 C kernel. The full decoder replay below includes both controls.

[Driver](../../../scripts/pbqp_mutation.py) ·
[Workflow](../../../.github/workflows/pavt-mutation.yml) ·
[Run 52118958441](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52118958441)
at `a7972985f638c7c39c7684dccfc029837168b01c`. [Full measurements](mutation.json)
include both IR and object hashes, schedules, triggered constraints
and raw timings. [Build configuration](config.txt) and [version](version.txt).

## Does this matter for an entire decoder?

In TAESD3 replace the 30 residual branch convolutions with explicit
lowering and a call to one of the tested FP32 kernels. Leave all
other decoder layers in PyTorch. Pack frozen weights and encode the
eight 128 by 128 [calibration inputs](../2026-12-27-pbqp-sat/capture/manifest.json)
before timing. Each invocation decodes one latent, including all
lowering, layout conversions and Python calls. Use one CPU thread,
run all variants on each latent before timing, then randomize the
order within each of 24 rounds (three per input). Measurements cover
one checkpoint and one image size. Ratios compare variants within
the same job only.

The first run uses a full channel-major im2col buffer and a contiguous
transpose at each site. A second run adds a channels-last path that
emits at most one microkernel tile per panel. For six rows the panel
is 6 × 576 floats, or 13,824 bytes. Full lowering at the 128 by 128
resolution requires 37,748,736 bytes for one matrix of patches.
These sizes describe logical temporaries, not measured memory traffic.
The panel variant changes layout, padding implementation, summation
order and temporary lifetime together. The scheduling comparison
within a given path keeps all these properties fixed.

| Execution path | Intel Xeon Platinum 8573C, ms | AMD EPYC 7763, ms |
|---|---:|---:|
| Native PyTorch | 63.83 | 122.57 |
| PyTorch with channels-last module weights | — | 105.38 |
| Full im2col, C 5×16 Greedy | 386.47 | — |
| Full im2col, C 6×16 Greedy | 437.98 | — |
| Full im2col, C 6×16 Greedy ordered | 382.71 | — |
| Full im2col, C 6×16 PBQP | 414.99 | 510.67 |
| Full im2col, C 6×16 PBQP ordered | 387.06 | 464.13 |
| Full im2col, assembly 6×16 | 389.41 | — |
| Panels, C 5×16 Greedy | — | 112.21 |
| Panels, C 6×16 Greedy | — | 208.74 |
| Panels, C 6×16 Greedy ordered | — | 109.42 |
| Panels, C 6×16 PBQP | — | 159.68 |
| Panels, C 6×16 PBQP ordered | — | 109.29 |
| Panels, assembly 6×16 | — | 108.71 |

The PBQP schedule change gives 1.076 [1.062, 1.105] on Intel with full
lowering, 1.096 [1.094, 1.104] on AMD with full lowering and 1.468
[1.460, 1.474] on AMD with panels. The corresponding change to Greedy
with panels gives 1.914 [1.893, 1.922]. The same AMD ordered PBQP
kernel with panels versus full lowering gives a ratio of 4.249
[4.242, 4.263]. Against assembly on the same panel path the ratio
is 0.992 [0.987, 1.007]. The channels-last PyTorch control is faster,
with a ratio of 0.966 [0.956, 0.973]. These intervals describe
repeated timings in one session, not machine-to-machine variation.

All tested generated and assembly paths agree exactly in output value
within each lowering order. Across all controls the maximum absolute
difference from the respective PyTorch output was below 8.4e−6.
The timing does not measure a complete XNNPACK runtime, threaded
inference or the encoder. Actual library dispatch may differ by host.

- [Full lowering](../../../.github/workflows/pavt-deploy.yml),
  [run 52119328770](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52119328770)
  at `c479ef38140c930b565888adcba68e4f8bf90d49`,
  [Intel results](full/replay.json).
- [Panels](../../../.github/workflows/pavt-panels.yml),
  [run 52119845975](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52119845975)
  at `830bf7e9d12705960285855f4e54ee53653acaf0`,
  [AMD results](panels/replay.json).
- [Decoder driver](../../../scripts/pbqp_deploy.py) and
  [bounded panel lowering](../../../scripts/pbqp_panel.c).
