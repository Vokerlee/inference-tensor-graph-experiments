# A BF16 record that trades four bits for five to meet a lane cap

[Fixed predictions](https://github.com/Vokerlee/tensor-inference-experiments/blob/0458d0fa555f4051c330d31649178d1d7220b849/data/side-record-20261227/README.md) ·
[Construction](../../../scripts/side_record.py) · [Converse search](../../../scripts/side_record_converse.py) ·
[Controls](../../../scripts/side_record_audit.py) · [Output](side-record.json) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52037780825)

**Decision.** Under the fixed native-product contract, 15 states
per channel suffice for 56 late visits. At 48 the exact minimum
is 21. A program with five-bit fields needs 42 visits. With
separated weights, independent output multipliers can eliminate
the need for a larger record. This counterexample limits the
scope of the design rule.

The [previous decoder](../2026-12-27-ordered-join/README.md)
minimizes reads of native results, allowing the entire input to
remain available. This test instead discards the original input
and permits arbitrary joint coding of additional information.
Only the side record is priced. Five early results remain live.

## What was excluded independently

For each of 112 independent ready inputs, the eight replies ask
for nearest-even signed digits at successive power-of-two steps.
Only 48 of the 256 lanes remain after 208 independent new inputs.
Five native products share a fixed scalar combining matrix across
each output vector. A three-dimensional projection annihilating
the matrix leaves an image that must be recovered entirely from
the record. With independent weight columns the record must
distinguish the product of those images. Correction addresses are
fixed for each reply. Integer corrections may be decoded arbitrarily.

The [reduction](../../../data/side-record-20261227/README.md)
uses only finite differences of *actual* attainable profiles. It
does not constrain the shape of the projected columns to intervals
or assume either proposed code. Both signs of zero are counted as
input words.

| Check | Result |
|---|---:|
| BF16 words with magnitude at most 127 | 34,302 |
| Distinct response profiles | 445 |
| Normalized lower blocks before the final column | 175 |
| Smallest number of distinct upper offsets | 6 |
| Complete normalized candidates below 21 states | 216 |
| Candidate and mask pairs inspected | 55,296 |
| Pairs passing the parity relaxation | 15,302 |

At least six offsets justify the final finite search since the
lower image already has at least 15 points. An integer correction
mask must span the three unit vectors modulo two. For 196 candidate
maps a single label met every passing mask. For the other 20 a
pair was necessary and sufficient. Even under this relaxation
one of at most two labels must visit at least 56 of 112 channels.
This excludes every smaller alphabet at the 48-lane cap. The
calculation checks the finite obstruction given the projection
model. It cannot certify the model's applicability to other hardware.

## Matching programs

The test compares exact integer outputs, including new operands,
with direct products on all 445 profiles distributed over the rows.
The input path uses a BF16 significand and exponent. The reference
rounds exact binary quotients independently. The dense panel uses
112 Walsh columns at 128 outputs. The separated control uses distinct
coordinate vectors. Each program computes five early products.

| Program | States per channel | Peak corrections | Peak late issues | Exact entries | Changed without correction |
|---|---:|---:|---:|---:|---:|
| Dense, tight | 21 | 42 | 1 | 4,096 / 4,096 | 3,868 |
| Dense, wide | 15 | 56 | 2 | 4,096 / 4,096 | 2,338 |
| Separated, separate decoders | ≤15 | 42 | 1 | 4,096 / 4,096 | 935 |

Every tested profile and group fit the digit range. The tight
program reached magnitude 65 in early inputs and four in late
corrections. The independent INT4 packing check covered all
33,218 BF16 words up to magnitude seven. It verified the ternary
record and the two partial-sum bounds 28,672 and 16,384 including
the signed weight endpoint −128.

## Replay and limits

With these report files and the scripts from
`0eb6e48e09da2fdce40574d376a6b2a84f6c3dbf`, run CPython 3.12.16
with assertions enabled from the repository root. Standard library only.

```sh
python -B scripts/side_record_audit.py
diff -u reports/statistics/2026-12-27-side-record/side-record.json side-record.json
```

All inputs were enumerated or generated. No trained activation
distribution, speed, energy, full result-store allocation or
application quality was measured. Reopen for data-dependent masks,
different output transforms or a different arithmetic contract.
