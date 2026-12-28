# Parallel PBQP Search with Squared Residuals

A filter contributes one graph with nine vertices and nine proposals per
vertex. Exact search certifies the optimum of the rounded filter objective.
[Fit a filter from your own patches](pbqp-fitting.md) or start with
the self-contained example. The following comparisons answer different questions.

| Question | Result | Reproduction |
|---|---|---|
| Can vertex order matter even with optimal labels tried first? | Over 66 graphs the volume order used fewer expansions than any one of the 32 fixed orders under that control. | [Oracle comparison](../reports/statistics/2026-12-28-pbqp-geometry/races/children/README.md), check 22 |
| Can a suspended search stay on one worker? | On 4,224 inputs the five-worker worst ratios are 2.486 for static orders, 1.999 with pauses on the same worker and 1.975 with migration. | [Schedules and CPU timings](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/ownership/README.md), checks 25–26 |
| Does less work to the first proof reduce batch time? | On both development batches, assigning each worker a separate graph was faster than running several orders per graph. | [Matched CPU races](../reports/statistics/2026-12-28-pbqp-geometry/races/matched/README.md), check 23 |
| Does the bound reduce export time? | At equal worker counts, 5.64× and 4.64× over reduced triple search with identical files per paired trial. | [Full export](#run-the-application) |
| Does exact search improve image quality? | The effect changed sign. The image reference is the published RGB image. | [Limits](#check-the-limits), [reference calculation](../scripts/pbqp_reference_check.py), check 24 |

Check numbers refer to the [offline verification archive](verification-archives.md).
Open its included `docs/pbqp-stopping.html` to inspect the first proof on
each graph. The analytical schedules count expansion rounds.

## Proofs and controls

**Search order and local alternatives**

- [An order that defeats the volume score](../reports/statistics/2026-12-28-pbqp-geometry/contrast/README.md) · [Exact check](../scripts/pbqp_cube.py)
- [Perfect child ordering against vertex choice](../reports/statistics/2026-12-28-pbqp-geometry/races/children/README.md) · [Discovery and proof](../reports/statistics/2026-12-28-pbqp-export/discovery/README.md) · [Which local results need verification](../reports/statistics/2026-12-28-pbqp-export/consensus/README.md)
- [When a finite beam misses the optimal cost](../reports/statistics/2026-12-28-pbqp-geometry/races/beams/README.md)

**Number of workers, live states and restarts**

- [One schedule attains three minima](../reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/README.md) · [Check the proof](../scripts/pbqp_joint_check.py)
- [When discarding work saves one live state](../reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/README.md#can-recomputation-save-storage) · [Restart intervals](../reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/restarts.json)
- [The exact cost of reducing seven states to six](../reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/README.md#meeting-all-three-minima-with-restarts) · [Check 11](../scripts/pbqp_eviction_check.py)
- [First proof delays with identical slots](../reports/statistics/2026-12-28-pbqp-geometry/races/cutoffs/README.md#when-does-restarting-actually-delay-a-proof) · [Check 12](../scripts/pbqp_stopping.py)
- [Scheduling charges and the effect of repeated dispatch](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/service.md)

**Worst ratio, individual deadlines and transfer**

- [Exact worst-case ratios and the cost of protecting individual deadlines](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/minimax.md)
- [Individual and joint delays](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/minimax.md#individual-and-joint-losses) · [Check 16](../scripts/pbqp_individual_check.py)
- [Does the five-worker advantage transfer?](../reports/statistics/2026-12-28-pbqp-geometry/latent/README.md)
- [How much delay is unavoidable with fewer workers?](../reports/statistics/2026-12-28-pbqp-geometry/latent/protected/README.md)
- [Two seven-worker schedules and a three-graph obstruction](../reports/statistics/2026-12-28-pbqp-geometry/latent/protection.md)
- [Fallback guarantee with eight workers](../reports/statistics/2026-12-28-pbqp-geometry/races/fallback/README.md) · [Verify the schedule](../scripts/pbqp_frame_check.py)

## Interactive examples

[Explore two real filter graphs](pbqp-witness.html). Download the HTML
file and open it locally. Try the last change, then remove any position
from the nine-site move. A separate control illustrates the fixed-order
race bound. The explorer has no external assets or runtime dependencies.

[Price of exactness](../reports/statistics/2026-12-28-pbqp-export/premium/README.md) compares complete exports with different files and checks local errors on new inputs.

[Explore search order coverage](pbqp-portfolio.html) in the same way.
Remove one order, inspect a layer and add a qualifying backup. The
example starts from the minimum covering set for TAEF1 with volume.
Scroll to resumable search and remove a worker. The explorer checks every positive weight in the capacity proof and replays the schedules on all exceptions to the volume rule.
[How five workers cover both decoders](../reports/statistics/2026-12-28-pbqp-geometry/races/schedules/README.md) gives the common schedule and the proof that four cannot suffice.

Reproduce the two main comparisons separately. The first starts
with integer graph costs. The second starts with floating-point
decoder weights and ends at file close. In the first comparison
we can test an independent solver on every archived input. In the
second we include the cost of generating the choices.

## Start with the graph checks

Run from the repository root. The following three commands require
Python 3.12 and NumPy 2.5.4. No model downloads, GPU, submodules or
ToulBar2 installation are needed to check the stored assignments.
Use Python with assertions enabled.

```sh
python3 -B scripts/pbqp_separation.py
python3 -B scripts/pbqp_check_single.py
python3 -B scripts/pbqp_export_check.py reports/statistics/2026-12-28-pbqp-export
```

1. [Exact bound](../scripts/pbqp_separation.py) eliminates real suffixes
   using rational arithmetic. At twelve vertices the deterministic
   worst case is 4,095 expansion rounds with one worker and no hint,
   or 16 with four workers or a two-bit hint. The constructed family
   is a proof check. It is not part of the decoder timings.
2. [Independent validation](../reports/statistics/2026-12-28-pbqp-geometry/compact/README.md)
   reads the 66 compact instances, recomputes 594 assignment costs
   and reports both wins and losses. To repeat the external solver
   runs, use the [single-core workflow](../.github/workflows/pbqp-single-core.yml).
3. [Export checks](../reports/statistics/2026-12-28-pbqp-export/README.md)
   verify reported hashes, work counts and matched timing ratios.
   Recorded elapsed times should not be expected on another host.

## Solve the archived graphs again

With GCC 13 and OpenMP on Linux, build the shared library in a
disposable checkout. The driver writes results in the working directory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared \
    scripts/pbqp_pivot.cpp -o orders.so
for model in taesd3 taef1; do
    python3 -B scripts/pbqp_native_race.py "$model"
    mv native.json "$model-native.json"
done
```

[Guaranteed coverage](../reports/statistics/2026-12-28-pbqp-geometry/races/coverage/README.md) gives explicit portfolios, lower witnesses and a transfer check between the two decoders.

The [worker comparison](../reports/statistics/2026-12-28-pbqp-geometry/races/README.md)
includes the fixed library, pilot selection, all order counts, machine
descriptions and cancellation timings. The median paired batch ratios
of four racing orders to independent volume orders are 4.298 and
3.297 on the development sample. The [full transfer](../.github/workflows/pbqp-order-transfer.yml)
tests the rules on all 2,112 output-channel graphs per decoder with
replacement calibration inputs. Rebuilding the guide requires 324
extra signed integers per graph in addition to the 2,997 cost entries.
These are solver inputs. They do not appear in the deployed file.

## Run the application

Follow the [decoder writer and reader](pbqp-certified-export.md) for a
single file with a rounding audit. Use the [paired experiment](../.github/workflows/pbqp-volume.yml)
to reproduce the complete export comparison. Its confirmation uses
eight different images and twelve paired rounds per decoder. Both methods
use four workers. Graph setup and search are timed separately from the
whole export. The 5.64 and 4.64 ratios compare complete file preparation
against exact search over triples after eliminating labels. They are
neither inference speedups nor parallel scaling factors.

## Check the limits

- [Earlier controls](../reports/statistics/2026-12-27-pbqp-applications/README.md)
  link the original data and procedures. The current paper uses filter
  graphs. Older applications have separate protocols.
- [All 4,224 filter graphs](../reports/statistics/2026-12-28-pbqp-export/radii/README.md)
  include 13 incumbents requiring all nine labels to change for any
  strict improvement. The archive includes small signed graphs with
  every submove checked.
- [Earlier enumeration](../reports/statistics/2026-12-27-pbqp-distance/README.md)
  explains why changing one or two labels can miss an improvement.
- [First image study](../reports/statistics/2026-12-27-pbqp-third/README.md)
  and [second image study](../reports/statistics/2026-12-27-pbqp-domain/README.md)
  must be interpreted together. The sign of the final image effect
  changed. The files and inputs changed across studies.
- [Negative controls](../reports/statistics/2026-12-28-pbqp-geometry/README.md)
  include recentering and static work donation. The first completed
  proof need not give the lowest aggregate batch cost.
