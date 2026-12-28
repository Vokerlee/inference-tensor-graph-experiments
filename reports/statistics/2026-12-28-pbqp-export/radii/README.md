# How many filter positions must be changed at once?

[Complete export](../README.md) · [Earlier subset](../../2026-12-27-pbqp-distance/README.md) ·
[Full scan](../../../../scripts/pbqp_radius.cpp) · [Witnesses](../../../../scripts/pbqp_radius.py) ·
[Independent subset check](../../../../scripts/pbqp_export_check.py) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/4614a9d91062c83faf32f5d02409c90ef4a6fb98/.github/workflows/pbqp-audit.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52216405184)

## Strict local minima

In a fresh fit of both decoders, start from the best of nine pair
descent runs for each of 33 × 64 graphs. The inputs come from the
exact fitting trajectory. Where the residual solver finds a strict
improvement, independently evaluate every one of the 9⁹ assignments
by accumulating original integer costs without pruning. Reprice the
best improvement at every distance and check the global minimum.
Distance counts changed positions from the pair incumbent. The code
also checks that each position in a nearest move changes coefficients.

| Decoder | Already optimal | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [TAESD3](taesd3/radii.json) | 2,024 | 25 | 11 | 17 | 10 | 14 | 6 | 5 |
| [TAEF1](taef1/radii.json) | 2,023 | 23 | 21 | 13 | 7 | 10 | 7 | 8 |

Pair descent already solves 4,047 of 4,224 inputs. Among 177 misses,
97 need at least five changes for any improvement and 13 need all nine.
The latter defeats every strictly improving move confined to eight
positions, from this particular assignment. A restart, a neutral move
or an uphill step can change the situation. No hardness claim for
arbitrary PBQP solvers or final image-quality claim follows.

Compare the separate [rounding audit](../README.md#which-optima-survive-cost-rounding)
carefully. Its TAESD3 table and file hashes differ, giving 91 rather
than 88 strict misses. TAEF1 hashes coincide. Do not combine the
two fits into one sample. These records count channel occurrences,
not statistically independent observations.

## An improvement that requires three simultaneous changes

Restrict each changed site to its original and proposed coefficient
vectors. Charge each vertex its change in cost alone. Charge each edge
the additional change obtained by making the two edits together. This
binary graph reproduces all subsets since no term depends on a third
choice. For each size, store the graph with the largest cost decrease
among the nearest improvements across all rows of that
size, separately per decoder. Ties use scan order.

For example, the largest three-site decrease for TAEF1 occurs at
zero-based layer 11, output 21. Change positions 1, 2, 8 from labels
2, 2, 2 to 3, 4, 3. In integer units the unary increments are
7,185,331,532, 1,783,403,878 and 5,376,402,279. The edges in
lexicographic order contribute −4,957,865,410, −11,316,136,984
and +1,860,373,213. Every one- and two-site move costs more. All
three together save 68,491,492 units. The best four-site move
saves still more. One integer unit is 10⁻¹² of local squared loss.

For any nearest improving set, every nonempty proper subset and its
complement have nonnegative cost changes. Their sum differs from the
full change only by the missing cross edges. Therefore every nontrivial
cut has negative total edge cost, with magnitude at least the gain.
A positive edge is possible, as the example shows.

## Reproduction and fields

Run the workflow above with each decoder. To check the records offline
from the repository root with only the Python standard library, run

```sh
python3 -B scripts/pbqp_export_check.py reports/statistics/2026-12-28-pbqp-export
```

- `rows` contains every miss, the starting cost followed by nine labels
  in `pair`, the optimum, nearest improvement, induced graph, and results
  by distance. Each distance entry gives the count of strictly improving
  label vectors, their minimum cost and one minimizer encoded in base nine
  with the first site most significant. Counts include label aliases.
- `samples` keeps the full 2,997 costs of one representative per observed
  distance, ordered by site, then lexicographic site pairs in row-major
  label order. The standard-library checker reprices every binary subset
  directly on these tables and checks the signed cuts on all 177 graphs.
- `recovered` sums the best local improvement attainable in one move of
  at most the indexed size, with a zero for each already optimal channel.
  Loss scales differ between layers. This sum is not an image metric.
- The [TAESD3](taesd3/cpu.txt) and [TAEF1](taef1/cpu.txt) host records
  accompany dependency and compiler versions. Audit duration excludes
  the separate exhaustive scan and is not a timing control.
