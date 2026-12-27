# Separate the fitting backend from the preview sample

[Third shard](../2026-12-27-pbqp-third/README.md) ·
[Fourth shard](../2026-12-27-pbqp-domain/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Changing only the availability of oneDNN during fitting reversed
the order of **single and pair descent** on both image samples.
Exact recombination beat both in all four cells of this diagnostic.
For fixed files, switching the image sample did not reverse the
ranking of any of the three methods. The earlier losses of exact
search on the [EPYC 9V45](../2026-12-27-pbqp-domain/README.md)
remain valid. This experiment does not identify their sole cause.

## Intervention

On one Xeon 6975P-C, encode the same eight OpenCV photographs
once, then hold the encoded FP32 tensor fixed. Fit TAEF1 with
four threads, once with PyTorch's oneDNN backend available and
once with it disabled during decoder fitting only. Each fit starts
from the same full-precision weights and uses its own upstream
outputs. The switch changes available implementations, not a
specified rounding mode. No inference backend is varied here.

[Verify](../../../scripts/pbqp_backend_transfer.py) each file on the fitting
inputs and check the hash before preparing its integer reader.
Use the same six prepared readers for both samples, always with
oneDNN enabled. Test the even zero-based indices 0 through 248 of
each previously examined 250-item archive. The 125 IDs, latent
hashes and image hashes in each sample agree with the corresponding
original records after index renumbering. These are reused inputs,
not additional independent test data.

## Replayed image error

Mean squared error against the stored image, multiplied by one
million. Each gain is one minus exact mean error divided by the
mean for the stated local method. Wins compare exact with pair
descent on individual images. The columns are descriptive.

| Fit with oneDNN available | Shard | Single | Pair | Exact | Gain vs single | Gain vs pair | Wins / 125 |
|---|---|---:|---:|---:|---:|---:|---:|
| Yes | 3 | 1475.7 | 1405.8 | 1388.3 | 5.92% | 1.24% | 72 |
| Yes | 4 | 1498.4 | 1459.5 | 1419.2 | 5.29% | 2.76% | 87 |
| No | 3 | 1438.4 | 1498.7 | 1388.4 | 3.48% | 7.36% | 109 |
| No | 4 | 1480.1 | 1547.3 | 1443.0 | 2.51% | 6.74% | 111 |

The stored payloads differ in 308,464, 306,978 and 307,571 byte
positions for single, pair and exact search, respectively. Exclude
the 64-byte header of each 524,108-byte file. These are packed
byte differences, not counts of modified weights. Comparable
byte differences can accompany quite different error changes.

With oneDNN available the exact and single file digests match
the original third-shard run, as do all 125 recorded source errors
for each. Only the single file digest matches the fourth-shard
photo run. Even that file's recorded errors are not bit identical
across the two machines. File identity and evaluation arithmetic
therefore need separate checks. No bound on variability across
machines or training sets follows from a single host intervention.

[Fit records](records.json) · [CPU](cpu.txt) · [Environment](environment.txt) ·
[Third inputs](third-inputs.json) · [Third errors](third-test.json) ·
[Fourth inputs](fourth-inputs.json) · [Fourth errors](fourth-test.json) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52162942042) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/cf491e30366333db0adea273f3635737223d0e46/.github/workflows/pavt-arithmetic.yml).
