# Which file would be deployed without reference photographs?

[Repeated fitting](../2026-12-27-pbqp-challengers/README.md) ·
[Fitting inputs](../2026-12-27-pbqp-domain/README.md) ·
[Backend intervention](../2026-12-27-pbqp-backend/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Decision

Given the original decoder, fitted files and eight representative
generator inputs, select the file with the least mean squared difference
from the original FP32 decoder after clipping the outputs. Do this
once before distribution. The deployed reader receives only one file.
The reference RGB images are used to audit the decision afterwards.

This is a **retrospective** check of that rule on already measured
files. The first eight inputs selected the best file for the remaining
images in six of eight comparisons. Some comparisons share files or
images. None of these counts estimates the probability of choosing the
right file on a new deployment.

## How large can a wrong decision be?

In each archive take every contiguous window of eight inputs with
wraparound. Use its complement for the test. A fixed file therefore
has the same average test error as its original mean. The oracle
chooses the file with least reference image MSE on each complement.
The excess for a rule is its average test MSE divided by the average
oracle MSE, minus one. The worst column is the largest individual
relative excess. Hits count windows where the FP32 rule and oracle
chose the same file. The RGB control can consult eight source images.
The windows overlap and are **not independent trials**.

| Archive and fit | First eight → test optimum | Hits | FP32 excess | RGB excess | Worst FP32 |
|---|---|---:|---:|---:|---:|
| EPYC 7763, photos | Pair → exact | 221/250 | 0.46% | 0.51% | 4.10% |
| EPYC 9V45, photos | Pair → pair | 205/250 | 0.84% | 0.83% | 5.81% |
| EPYC 9V45, generator | Single → single | 127/250 | 0.30% | 0.59% | 2.44% |
| EPYC 9V45, all six | Generator single → same | 123/250 | 0.62% | 0.72% | 14.06% |
| Xeon, third, enabled | Exact → exact | 74/125 | 0.56% | 0.75% | 1.61% |
| Xeon, third, disabled | Exact → exact | 123/125 | 0.06% | 0.12% | 4.06% |
| Xeon, fourth, enabled | Pair → exact | 85/125 | 1.19% | 0.33% | 6.10% |
| Xeon, fourth, disabled | Exact → exact | 119/125 | 0.13% | 0.22% | 2.83% |

The Xeon intervention varies oneDNN availability during fitting only.
Each three-file comparison includes single-position descent, two-position
descent and exact selection. All six combines the two calibration sources.
The six-file rule has an attractive mean but occasionally selects the
wrong source with a large penalty. Fixed generator single descent wins
on that archive. The extra selection cost includes the original decoder
and all candidates. For six files the median sum of recorded inference
times for eight inputs is 12.94 s. This replay excludes fitting, packing,
I/O and scoring overhead and does not time the selector itself.

## Matched-input check

On the same 125 fourth-shard inputs, the EPYC 9V45 and Xeon 6975P-C
photo fits produced the same single-site file. Both mean MSE values
round to 1498.4 in millionths. The two exact files differ. Their means
are 1527.5 and 1419.2, respectively, compared with 1458.3 and 1459.5
for the pair files. The exact versus pair ordering thus reverses even
when the image set is identical. Both fitting and evaluation hosts
changed. This comparison alone cannot isolate their effects.

[Replay](../../../scripts/pbqp_file_choice.py) · [Results and per-file losses](selection.json) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52165029933) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/57719e67fb4fc47064e56ab27005879faa928d9b/.github/workflows/pavt-file-choice.yml).
