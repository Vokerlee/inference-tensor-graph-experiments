# How many future precision requests determine the next kernel?

[MobileNetV2 source profiles](../2026-12-27-pbqp-mobile/README.md) ·
[ResMLP-12 source profiles](../2026-12-27-pbqp-axis/README.md) ·
[Table compiler](../../../scripts/layout_lookahead.py) ·
[Complete inference](../../../scripts/layout_replay.py)

## Decision

When a controller reveals a precision mask per block, a dispatcher must
choose a kernel before seeing all later masks. We require the minimum
**sum of profiled costs** for every allowed mask sequence. The precision
policy, error estimates, model and allowed kernels are inputs. There is
no optimization of quantization accuracy in this comparison.

On both original AMD profiles a dispatcher with no preview of the next
mask suffices. On the fresh Intel profiles the minimum varies from zero
to three future blocks. The two two-thread ResMLP profiles agree on
three. A depth certified for a cost table need not transfer to a
different session or thread count. Profile differences include noise.

## Decision procedure

Group the residual connections within the original blocks. The boundary
has two possible formats. For fixed incoming format, mask and outgoing
format, retain the least expensive kernel. Charge conversions at their
actual consumers, including the final return. At the end of the visible
window compute the minimum and maximum of the suffix cost for starting
in format 1 minus that for format 0. A two-state update is monotone in
this scalar for each mask, in either direction. Propagate both endpoints.

For each incoming state and visible word, accept an edge only if it
minimizes cost at both endpoints and the successor still admits a policy
for every next revelation. Resolve ties after this test. Require coverage
of every initial word from the actual source format. Search depths 0 to 3
in order. The extra masks exclude the current one. All allowed masks at
each block are independent, including requests outside the calibration
budgets. See the [independent cut check](../../../scripts/layout_cuts.py).

## Captured measurements

| Profile | Threads | Minimum lookahead | Worst greedy excess in model, ns |
|---|---:|---:|---:|
| Original MobileNetV2 | 1 | 0 | 0 |
| Original ResMLP | 1 | 0 | 0 |
| Fresh MobileNetV2, both repeats | 1 and 2 | 0 | 0 |
| Fresh ResMLP, first | 1 | 0 | 0 |
| Fresh ResMLP, second | 1 | 1 | 3,689 |
| Fresh ResMLP, first | 2 | 3 | 217,016 |
| Fresh ResMLP, second | 2 | 3 | 188,798 |

Greedy minimizes current cost with the known incoming format, including
the exit on the last block. Its worst loss is the largest difference
between its path and another path on the same word. A maximum-cost DP
over pairs of formats gives an attaining word. This differs from a lower
bound against every causal algorithm.

On the original two profiles, frozen dispatch returned the same routes as
full planning on the four archived budget requests. The [planning run](lookahead.json)
also checks 1,024 seeded mask strings on each graph and direct three-block
enumeration. Python time per complete plan fell from 4.65 to 1.91 microseconds
for MobileNetV2 and from 3.34 to 1.71 for ResMLP. These are medians of 31
rounds, on the [planning host](environment.txt), excluding profiling and
one-time compilation. The budgets select examples only. Multiplying prices
of explicit copies by zero or two is a sensitivity test. Within ResMLP
labels, transposes stay inside the measured block cost.

## Independent execution check

Use one [Intel host](replay/cpu.txt), with two new measurements per
thread count. Keep checkpoints and input digests identical. Rebuild the
tables from 21 samples after three warm-ups on a single calibration image.
For each profile execute the four previously recorded precision requests
and the worst greedy word for that profile. The latter is selected and
must not be treated as typical. Include complete networks, conversions
and quantization. Compare the table with the offline plan, greedy, a
reused plan and a fixed-format rule. Charge every physical kernel in the
current profile even if its old cost was lower. No classifier accuracy
claim is made. MSE and top predictions are relative to the offline route
with the same requested precision.

In 50 shuffled rounds after four warm-ups, ten images are reused five
times. For the two-thread ResMLP stress words, offline and greedy medians
were 17.678 versus 17.954 ms and 16.594 versus 16.854 ms. On the one-thread
repeat with positive greedy excess, the model ranking reversed in execution
(19.276 versus 19.094 ms). The certified optimum is specific to the table.
A change of costs, numerical requirements or available implementations
requires a new check.

## Reproduction

The Python standard library suffices to replay the [planning workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/d8bb723578b4c2f61ba4a4cc2a356d6746ae83b0/.github/workflows/layout-lookahead.yml).
Run `python3 -B scripts/layout_lookahead.py` from the repository root.
[Planning run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52196828182).
The [execution workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/f8346975a469ea85f80adad6508588858a9343eb/.github/workflows/layout-replay.yml)
pins the packages, inputs and model revision. [Execution run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52198216530).
The [replay directory](replay) includes the raw times, row costs, masks,
route mappings and [software versions](replay/environment.txt).
Use `python3 -B scripts/layout_cuts.py reports/statistics/2026-12-28-layout-lookahead/replay`
for a separate check of minimum preview lengths and counterexamples.
