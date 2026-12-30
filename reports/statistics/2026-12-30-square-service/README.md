# A square schedule with a shifted partial sum

[Predictions](../../../data/square-service-20261230/README.md) ·
[Replay](../../../scripts/verify_square_service.py) · [Results](square-service.json)

## Decision

A serial 256-row by 128-column byte array with a 15-bit shift
after row 128 can finish this layer in **134,715 model ticks**.
The [fastest archived strip schedule](../2026-12-30-weight-arrivals/README.md)
uses 152,570 ticks. Even a strip program sustaining nine issues
per four positions with free staging would need 147,456 ticks.
The counts include no clock or area estimate. The two programs
meet the same activation error bound but quantize different
windows. Their byte outputs need not coincide.

The shift is conditional on a wide local port. Changing the
write path to 384 bytes per tick puts this full-word schedule
above the old schedule even with ideal streaming. The
[strip return](../2026-12-30-strip-service/README.md) fits
24 bits per column. A compressed square return or an inverse
before storage would need a separate comparison.

## What was checked

The [group ranks](../2026-12-30-grouped-banks/README.md)
and [signed widths](../2026-12-30-square-return/README.md)
refer to identical sets of ten filter digests. The largest
absolute prefix and suffix bounds are 59,544 and 10,248.
Each column adds the suffix to the shifted prefix modulo
2^32. Extract the signed low 15 bits. Add one to the upper
17 bits when the low field is negative, then interpret the
result modulo 2^17 as signed. This handles the borrow.

For a numerical test, use the transfer bank in the saved
record and a designed input with four peak bands. Of 16,384
square tiles, 3,136, 4,032, 4,096 and 5,120 used steps 1, 2,
4 and 8 respectively. The reconstruction and the final
[conditioned readout](../2026-12-30-conditioned-image/README.md)
agreed with integer correlation on the same codes across
8,388,608 channel outputs. Omitting the correction corrupts
8,361,935 intermediate prefix values. This count does not
refer to final bytes. It is one full numerical image, not
ten image-quality tests.

## Resource ledger

Offsets below start at tick zero with empty local stores.
The first 1,153 ticks pay for the bias, transformed weight
panels and a 128-tick guard. Groups of 128 tiles alternate
banks every 1,024 ticks. A group is written tile by tile
and served panel by panel. Results take the reverse route.
One tick earlier at the return-bank handoff causes a conflict.

| First tick | Stream | Work per tile |
|---:|---|---|
| 1,153 | Raw staging | Eight 256-byte reads, including hits |
| 1,195 | Argument fill | Eight 256-byte transformed vectors |
| 2,219 | Matrix issue | Eight requests per tile in panel order |
| 2,604 | Local result | Eight 512-byte writes in panel order |
| 3,628 | Gather | Eight 512-byte reads in tile order |
| 3,647 | Final write | Four 128-byte site records |

The last write finishes at the exclusive tick 134,715.
A two-row store and two latches fetch 33,282 distinct input
words once. Of the remaining accesses, 65,278 use the store
and 32,512 use a latch. At most 309 scale tags are live.
The shared store holds 17,171,072 bytes. Reservations on
the argument and return sides are 1,114,112 and 1,179,648
bytes. Weight streaming needs its own 256-byte local read.
Staging and transform registers are independently accessible.

| Restricted resource | Lower bound in ticks | Fixed demand |
|---|---:|---|
| Local result write at 384 bytes per tick | 174,763 | 131,072 full returns of 512 bytes |
| Converter at 128 entries per tick | 262,144 | Eight vectors of 256 per tile |

The second bound prices repeated conversion. It does not
rule out reusing converted values. The checker verifies
address lifetimes, cell timing inequalities, tags, inverse
dependencies and arithmetic separately. It assumes the
specified comparator, converter, vector and alignment stages.
No end-to-end inference time or device energy was measured.

## Reproduction

Use the [merged checker](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/4fbbc8e0a54d67c9a56511102e23a36850eb7e08)
and [workflow](../../../.github/workflows/square-service.yml)
with Python 3.12.16 and NumPy 2.5.4. Run
`python -B scripts/verify_square_service.py` from the root with
assertions enabled. The checker verifies three archived
inputs and the pinned weight digest. The generated
`square-service.json` must match SHA-256
`b627a6be9ed408543205f172ed279805544ab874e7a57c1b4bed10d879d96650`.
[Hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52834491388).
