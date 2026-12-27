# Which PBQP residuals can justify a device launch?

[Application pilots](../2026-12-27-pbqp-applications/README.md) · [Verified integer curves](../2026-12-27-pbqp-frontier/README.md) · [Independent output checks](../2026-12-27-pbqp-kodak/README.md)

## Main decision

Duplicating pair tables per surviving count tuple loses to the complete
four-worker host search before launching a kernel. Shared option IDs
and a second factorization of the same objective remove that obstruction.
This is a necessary test for a serial host → device → host schedule.
No GPU was run. The indexed version leaves room for transfer and search,
but the many lookups per assignment could consume that margin.

## Matched work

Use the [driver](../../../scripts/pbqp_device.cu), [capture program](../../../scripts/pbqp_device.py),
[workflow](../../../.github/workflows/pavt-dispatch.yml) and [host record](host-parity.json).
Both encodings start with the same projected costs, sorted index and
independent minimum-unary assignment of the lowest-bound tuple per budget.
Keep this upper bound fixed. For each eligible count tuple, retain every
option whose excess over its group minimum is at most the gap between
the incumbent and tuple bound. Other options cannot participate in any
tie or improvement since each remaining increment is nonnegative.

The remaining Cartesian products contain 2,367,689 assignments across
553 boxes for TAESD and 2,047,154 assignments across 520 boxes for
TAESDXL. Partition at 1,024 assignments per slice. The two paths evaluate
the same sets, with 2,722 and 2,389 slices respectively. Selection within
a slice uses 128 logical lanes. The host checks both rank mappings, every
slice reduction by serial combination and all 382 final (score, option)
pairs against the verified exact host solver. It cannot check warp
synchronization, actual copies or device arithmetic.

- [Explicit representation](https://github.com/Vokerlee/tensor-inference-engine/blob/e1e687f9824b334d49bbfdef0a8b4153fde2f7fc/docs/pairwise-boxes.md).
  Pack four option lists with unary costs and six dense pair tables per
  box. Each list is ordered by mask for ties.
- [Indexed representation](https://github.com/Vokerlee/tensor-inference-engine/blob/e1e687f9824b334d49bbfdef0a8b4153fde2f7fc/docs/indexed-factors.md).
  Each box refers to four prefixes of shared lists by offset and length.
  The masks still occupy 9, 9, 9 and 3 bits. Evaluate the 30-bit
  assignment with a different partition into C equal chunks of K bits.
  An interaction belongs to a unary lookup if its two sites share a
  chunk and to one cross-table otherwise. Every term is counted once.
  Each packet is 24 bytes, a slice is 8 bytes and the 1,544 shared IDs
  take 3,088 bytes. For both paths each returned winner takes 16 bytes.
  Resolve ties by the original four masks in order, even when the
  visitation order differs.

For the indexed path the table size in 64-bit words is
C × 2^K + C(C−1)/2 × 2^(2K). A rank uses C(C+1)/2 cost lookups.
K=3,5,6 imply 55,21,15 lookups respectively. A smaller upload can
therefore require more on-device work.

## Same-host comparison

[Build and replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52108309146)
on AMD EPYC 9V74, two warmup rounds and nine shuffled measured rounds.
Sizes are exact buffer lengths in bytes for the serialized launch, including
the whole scoring table every time. Times are CPU medians in microseconds.
Start after common projection and indexing. Preparation includes validation
and host output allocation. CPU controls solve all budgets with one or
four workers, updating bounds during search. They have less work than
the fixed-bound parallel batches.

| Decoder | Table format | To device | From device | Prepare | Merge | Remaining |
|---|---|---:|---:|---:|---:|---:|
| TAESD | Explicit | 4,274,312 | 43,552 | 7137.4 | 42.6 | −6700.2 |
| | K=3 | 61,816 | 43,552 | 97.9 | 10.4 | 521.0 |
| | K=5 | 162,552 | 43,552 | 123.9 | 8.9 | 447.3 |
| | K=6 | 368,376 | 43,552 | 248.0 | 8.7 | 338.1 |
| TAESDXL | Explicit | 3,291,744 | 38,224 | 4493.1 | 32.6 | −4102.6 |
| | K=3 | 58,360 | 38,224 | 88.6 | 9.6 | 390.8 |
| | K=5 | 159,096 | 38,224 | 112.7 | 8.4 | 346.2 |
| | K=6 | 364,920 | 38,224 | 228.7 | 7.9 | 233.2 |

The four-worker CPU medians are 618.9 and 502.4 μs. Remaining is the
median of paired CPU time minus host preparation and host final merge.
It must pay for copies, launch, synchronization, device work and remaining
overhead. This optimistic margin is a measured screening statistic,
not a confidence bound on future performance. Host lane emulation time
is excluded from the margin and never used as predicted CUDA latency.
The host replay in the raw record also includes its own emulation time.

## Alternative work splits

[Option elimination](../../../scripts/pbqp_residual.hpp) · [TAESD](taesd-residual.json) · [TAESDXL](taesdxl-residual.json).
Rows in counts record budget, descent flag, three unary-only counts,
three post-filter counts and passes. Each triple is states, words
excluding six header words and number of nonsingleton domains.

Fix an option and add its adjusted unary excess to the minimum of
neighbor unary excess plus incident cost at each other vertex. This
sum is a lower bound since all remaining edges are nonnegative. Delete
options strictly above the gap and repeat until stable or a domain
empties. With an initial descent, this leaves 72,049 and 62,998 states.
Of 413 nonempty boxes per model, respectively 290 and 310 have at most
two nonsingleton domains. A dense final kernel is unnecessary there.
[Explicit routing](dispatch.json) times both sending all boxes and
resolving boxes below 128 states on the host. Even that hybrid exceeds
CPU time in preparation. [Indexed staging](shared/dispatch.json) omits
validation and output allocation. Use the matched table above for the
comparison. These are separate timing series.

## Execution and replay

[Assembler output](ptxas.txt) from CUDA 12.8.1 targeting SM89 records
62 registers per thread for explicit boxes, 48 for K=3 and 40 for K=5
or 6. Each uses 64 bytes of shared memory per block for warp minima.
These static resource counts do not measure occupancy or throughput.

Use the engine revision from the submodule, build in the repository
root and use the explicit device flag only on a CUDA host. Preserve
host and GPU details, driver, runtime, power policy and clocks with the
result. A device run checks all solutions before reporting any timing.
The program allocates a 32 MiB workspace once, records setup separately
and transfers the input on every call. It synchronizes between phases.
The device timing protocol uses two warmups and 31 shuffled rounds.

```sh
engine=deps/tensor-inference-engine
python3 "$engine/scripts/fetch_cuda_toolkit.py"
"$engine/.toolchains/cuda-12.8.1/bin/nvcc" -std=c++20 -O3 -arch=sm_89 \
    -Xcompiler=-fopenmp -I"$engine/include" scripts/pbqp_device.cu \
    "$engine/src/pairwise_boxes.cu" -o replay
python3 scripts/pbqp_device.py ./replay reports/statistics/2026-12-27-pbqp-anchor out --cuda
```
