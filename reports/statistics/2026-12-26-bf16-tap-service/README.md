# Can a shared input narrow the tap read without duplicating the skip?

A grouped code preserves the original 64 BF16 words and every allowed
signed dyadic tap answer. With streaming window reuse the two codes
require the same interior line reservation. They use fewer local
transfers than an independent six-bit tap field per lane. Neither
justifies an accelerator speedup on its own.

[Predecessor](../2026-12-26-taesd-shared-input/README.md) ·
[Digit coverage](coverage.json) · [Port schedules](service.json)

## Scope and expectation

Keep the previous 1024-square block, three stride-one padded 3 × 3
convolutions and one skip from the original input. Use the same
signed first digit bound of seven and subsequent unsigned bound
of fifteen. Only the storage of the original input changes. The
convolutions consume exactly the same digits. The test reuses the
geometry and numerical contract, with no new trained checkpoint.
It examines the first activation interface for every allowed lane.

Before execution the proposed pairs of first and additional widths
were (20, 42) and (21, 40) bits per group of four. Equal bit traffic
was expected at two delayed tap passes, since a two-byte saving per
site on both write and skip offsets two wider tap reads. A collision,
an inadmissible rounding result, a stale address or an unsatisfied
deadline invalidates the corresponding implementation. A direct
lane layout or replay may remove the advantage under another
physical constraint. This is a construction check on the development
contract, without a separate prediction on a new model.

## Reproducing the checks

Use the Python 3.12.16 standard library with assertions enabled at
[the implementation revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/67fc7d317f3ff1b16dfdecda56a995b4609e5b55).
The [hosted check](../../../.github/workflows/dual-bf16.yml) uses
these commands from the repository root.

```sh
python -B scripts/audit_bf16_tap_record.py --output coverage.json
python -B scripts/check_tap_record_service.py --output service.json
```

[Encoder](../../../scripts/bf16_tap_record.py) ·
[Oracle](../../../scripts/audit_bf16_tap_record.py) ·
[Line model](../../../scripts/check_tap_record_service.py)

## What is exact?

For 64 finite BF16 lanes in [−8, 8], the exponent is the least
integer E in [−127, 1] covering the peak by 7 × 2^E. A later
window takes the maximum of these exponents. A tap must return
round-to-nearest-even of the original value divided by the eventual
step. Repeated rounding of a fine digit is insufficient. Retain the
decision at the single coarsening where the digit lies on a midpoint.
Store the original offset within this class, including the two
signs of zero. Rank four lanes together to route excess offset
bits through unused first-field values.

The reference uses exactly representable BF16 values decoded by
the binary32 interchange format, binary64 scaling by powers of two
and even rounding. The implementation uses integer shifts, masks and
magnitude intervals. All 2,204,418 admissible word/exponent pairs
agree for distances zero through three. Larger distances give zero
since the magnitude is at most seven fine steps. Both directions
of the rank map agree on all reserved ranks, 1,044,864 and 2,072,064
respectively. Both encoders restore one representative per profile
in all 707,281 four-lane profile products at E = −2. An additional
516 constructed sites per format check packing and scale selection
at all 129 exponents. These are exhaustive component checks and
selected full records. We did not enumerate all 64-lane inputs.

## Port contract and controls

One logical tick accepts one new site. Stage j produces site i at
tick i + j × 1025. Pad outside the row and image. A horizontal
shift window keeps the three columns, with the newest row forwarded.
Each stage needs its input row again at ages 1024 and 2048. The
older stream omits the last row. The original skip is used at age
3075. Each intermediate ring stores 41 bytes per site.

The shared scratch port moves aligned 256-byte lines. Dense fields
may cross lines. Prefetch reads twelve ticks before the first byte
is needed. Release writes after the final byte is available. The
FIFO serves the oldest released request first, breaking ties by
stream index. At a reservation P it offers floor(t P / 256) slots
before tick t. Every address is checked against the most recent
write to its circular slot. The verifier's tags are unnecessary
for the static schedule.

A stream of width w bytes reserves two staging lines plus
ceil(13 w / 256). The ring reserves one guard line in addition to
ceil((maximum age + 1) w / 256). Charge one control line per stream,
nine horizontal records per stage rounded up to lines and six
working lines. Scratch figures include these allowances. The
smaller predecessor counts used a different staging model.

| Source layout | Tap / complete bytes | P | Actual lines | Scratch bytes |
|---|---:|---:|---:|---:|
| Shared BF16 | 128 / 128 | 758 | 3,103,928 | 586,240 |
| Separate raw and early-release tap | 41 / 169 | 625 | 2,559,508 | 669,440 |
| Six first bits per lane | 49 / 129 | 602 | 2,465,268 | 589,056 |
| Four lanes, 20 + 42 | 41 / 125 | 578 | 2,366,996 | 576,768 |
| Four lanes, 21 + 40 | 43 / 123 | 578 | 2,366,988 | 570,624 |
| External skip replay | 41 / 41 local | 369 | 1,510,932 | 270,336 |

The direct six-bit format assigns 28 symbols to nonzero profiles,
and 32 to zero profiles with five payload bits. Each lane keeps
ten additional bits. The extra byte stores the exponent. Its line
schedule is checked, not a separate implementation of this codec.

The maximum wait was four ticks across the six plans. The last row
accounts for the eight-line difference between the grouped codes.
The external replay plan additionally needs 134,217,728 source bytes
at the right deadlines. It wins on local transfers if the original
source is cheaply available. Supplying this stream from an external
copy, its staging and its arbitration are outside the local schedule.

## Interpretation

One logical tick need not be one hardware cycle. The test excludes
weight service, upstream input, final output, matrix and vector
latencies, packing throughput, and hardware for staging ports.
A time gain requires a binding scratch interface and sufficient
encoding and decoding service. The command schedule can be generated
in software. Revisit the decision if the format can change with
future scale availability or if a competing schedule removes a pass.
