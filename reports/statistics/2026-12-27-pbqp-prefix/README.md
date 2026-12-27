# Do conditional quartet updates save time at identical decisions?

[Application group](../2026-12-27-pbqp-applications/README.md) ·
[Mixed 12-bit code and decoder comparison](../2026-12-27-pbqp-quartet/README.md)

**Decision.** Minimize the last free integer analytically. On a
fixed calibration instance this returned the same codes as the
enumerating update at lower elapsed time. Scheduling independent
output channels on four CPU threads also paid off. These effects
refer to fitting the filters, not to decoder latency.

## Comparisons

Use the full 30-layer TAESD3 calibration path. The row solver uses
the same initialized codes, fields, prefix sums, acceptance order,
tie rule and six-sweep cap in all three configurations. For each
of 30 layers, the three configurations consume identical input
bytes and return identical integer values and counts of changed
quartets in every run, including warm-up. Only then can that layer
supply inputs to the next one. This is a local-search benchmark,
not a comparison to global enumeration of the network.

The exhaustive control visits all 2,401 dense and 1,350 sparse
labels per local update. The conditional routine computes 343+90
candidate minima for the same objective. Both use factored pair
costs. Neither materializes a quadratic-sized label table.
An OpenMP static schedule assigns each of 64 independent rows
to a worker. Threads bind to distinct logical CPUs. Host AMD EPYC
7763, GCC 13.3.0, C++20 with -O3 -march=native -ffp-contract=off.

For each layer shuffle the configurations in a warm-up and eleven
measured rounds. Sum each round number across the layers before
taking a median. The process measurement also charges Python
request serialization, hashing, process startup, pipe traffic and
reading the result. Both columns exclude constructing moments and
checking the resulting filters in the network.

| Method | Threads | Search (ms) | With process costs (ms) |
|---|---:|---:|---:|
| Enumerate | 4 | 3663.88 | 4199.88 |
| Conditional | 1 | 3297.39 | 3821.03 |
| Conditional | 4 | 1356.64 | 1900.34 |

Median paired time ratios with 95% percentile intervals over 5,000
resamples of round indices. Both numerators are compared to the same
four-thread conditional run. Multiplying the ratios is invalid.

| Comparison | Search | With process costs |
|---|---:|---:|
| Enumeration vs conditional at 4 threads | 2.685 [2.674, 2.745] | 2.204 [2.194, 2.242] |
| Conditional at 1 vs 4 threads | 2.432 [2.414, 2.454] | 2.011 [2.000, 2.020] |

[Workflow](../../../.github/workflows/pavt-prefix.yml) ·
[Measurement](../../../scripts/pbqp_prefix.py) ·
[Implementation](../../../scripts/pbqp_quartet.cpp) ·
[Run 52126089994](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52126089994)
at `70ac5ebbc3285421571669bc7d30acbd93fd6cbb`.
See [trials](timing/trials.json), [summary](timing/summary.json),
[layer hashes](timing/plan.json), [host](timing/cpu.txt),
[compiler](timing/compiler.txt) and [packages](timing/environment.txt).

## Does numerical drift change the method comparison?

The measured layer hashes above did not match the Intel Xeon 6975P-C
TAESD3 quality run. Separate two questions. Does the solver see the
same problem after recapturing the activations? Can compiler options
change the result with identical captured bytes?

On an AMD EPYC 7763, calibrate the same eight images with the PyTorch
oneDNN toggle enabled and disabled. For each backend and each layer
on the native trajectory run the native and -ffp-contract=off builds
on the exact same bytes. Independently propagate the native and
contraction-disabled plans to see how arithmetic affects the next
inputs. Re-enable the default backend for evaluating all four
decoders on the same 200 test images. Use the same compiler, sources
and -march=native except for the contraction setting.

| Calibration | C++ build | Layers matching benchmark | Clipped FP32 MSE ×10⁶ |
|---|---|---:|---:|
| Default | Native | 8 | 972.770 |
| Default | Contraction disabled | 30 | 972.430 |
| oneDNN disabled | Native | 0 | 982.774 |
| oneDNN disabled | Contraction disabled | 0 | 982.709 |

None of the four rows reproduced the 30 input hashes from the Intel
quality run. The two builds on identical per-layer inputs changed
690 of 1,105,920 integer entries along the default native trajectory
and 651 along the oneDNN-disabled native trajectory. The builds
can differ near decisions even when the calibration input bytes are
held fixed. The difference between two hosts cannot be attributed
solely to instruction contraction because the input hashes also
differ. Repeating the benchmark configuration reproduced all 30 of
its layer hashes and retained a 15.92% and 37.99% advantage over
fitted dense W3 and two-slot W4 under the same compiler setting.
A fixed host comparison is stronger evidence of matched work than
recapturing a problem under a different math library.

[Audit workflow](../../../.github/workflows/pavt-audit.yml) ·
[Driver](../../../scripts/pbqp_quartet_audit.py) ·
[Run 52126627980](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52126627980)
at `24123adeae2d87c5490fa5b33e660a19c083bbc4`.
[Input and plan hashes](audit/audit.json), [paired test](audit/test.json),
[host](audit/cpu.txt), [compiler](audit/compiler.txt) and
[packages](audit/environment.txt). The check covers a second run on
one CPU model. It does not characterize all platforms or calibration
sets.
