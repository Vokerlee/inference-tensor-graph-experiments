# When four activation bits need different stores

For the proposed TAESD interface, a 68 KiB working store admits
a raster program for nonnegative digits 0–7. It excludes **every**
one-visit program for digits 0–15, even after the residual addition,
ReLU and BF16 readout. If the original operand is already addressable,
1,418 extra vector visits suffice for 0–15 in the same store. These
are different numerical contracts. The repeat program preserves the
0–15 contract. Switching to 0–7 need not preserve its answers.

## What was held out

The [frozen prediction](https://github.com/Vokerlee/tensor-inference-experiments/blob/bcab5ab3c02152fc1d974daabcee709cdbfa870d/data/taesd-receiver-20261226/README.md)
selected a different decoder, an internal filter with 64 channels,
a post-addition receiver and a common capacity before the coefficient
check. The [SDXL window study](../2026-12-25-sdxl-window-frontier/README.md)
supplied the proof strategy and a packing control. No SDXL coefficients
enter this test. The TAESD architecture was known. The two checkers
share one checkpoint and one range reader, so this is one transfer
test with two arithmetic checks.

The [source block](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/taesd.py#L14-L27)
and [decoder](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/taesd.py#L49-L57)
identify the third convolution of the last residual block.
The header confirms the three kernels, absence of skip parameters
and the following RGB projection. The reader took the header and
147,712 coefficient bytes from the pinned decoder. See
[receipt and per-filter witnesses](certificate.json).

## Numerical check

Both modes use per-output W8 scales and one dyadic scale selected
from the actual 3 by 3 window. The [contract](../../../data/taesd-receiver-20261226/README.md)
specifies exact integer dots, FP32 rounding boundaries and the skip.
Only the final BF16 vector must be delivered. The inputs are independent
nonnegative BF16 activation vectors in [0, 8]. The separate nonnegative
skip can be read by address. For the lower bound a single skip vector
is fixed across the image and across all histories, even if known to
the program. No claim is made that the trained prefix can supply
every such pair of tensors.

| Required observation for 0–15 | Result |
|---|---|
| Distinct early digit tuples per lane | 29 at five dyadic steps |
| Full rank at all four corners | 64 each modulo 65,537 and four nonzero integer determinants |
| Earlier sum can be distinguished through the final output | 2,880 of 2,880 channel, hole and step cases |
| Separate interval audit | 14,331 strict subintervals cover 131,191,616 integer background entries across cases, zero failures |

For any hole, a reserved lane with digit 15 forces the requested
step. All other lanes at this tap can vary over 0–15. The checker
finds a consecutive interval of attainable integer offsets.
For each admissible earlier sum the two endpoints give different
rounded answers. The first check bounds both FP32 rounding errors,
tests positivity at the high endpoint and bounds the BF16 error
when both arguments remain positive. The [audit](audit.json)
instead evaluates the actual rounded function with integers on a
dyadic grid. It subdivides the earlier sums until the maximum left
answer is strictly below the minimum right answer in each interval.
The large count includes overlapping ranges for different cases.
It is not a sample count of natural activations.

For two earlier integer sums differing by a positive integer,
equality at every common offset would make this monotone function
constant across each pair and hence across their union. Consecutive
offsets make those intervals touch. That contradicts the endpoint
check. Thus some common completion exposes the difference. An
invertible corner separates any distinct early digit vectors at the
chosen step. No single completion must expose every difference.

## From the checks to a storage decision

Apply the [one-visit window argument](../2026-12-25-sdxl-window-frontier/README.md)
on the 1024 square. At a spatial cut at least 2 × 1024 − 8 = 2,040
visited corners of one orientation still have a hole in their shifted
windows. Equal states must leave the same sites unvisited, since
a deterministic continuation must finish the grid exactly once.
Among differing exposed sites choose the last one in the corner
direction. All other seen taps at its shifted center agree. Delay
and the above separation contradict identical states. With independent
uniform early words the probability of any stopped state is therefore
at most 29 raised to minus 2,040 × 64. The corresponding minimum is
634,258 bits, or 79,283 whole bytes. The budget has 557,056 bits.
This is a deduction from the spatial argument and numerical checks,
not a measured peak of an implementation.

| Program | Record | Peak bytes including work | Repeated vectors |
|---|---:|---:|---:|
| 0–7 raster | 33 B | 69,376 | 0 |
| 0–15 two stripes | 41 B | 69,632 | 1,418 |
| 0–15 raster with 84 KiB available | 41 B | 85,760 | 0 |

At a site's own exponent keep the nearest digit and one rounding
decision. For nonzero digit n, coarsening can hit a half-integer
only at distance one plus the number of trailing zero bits in n.
Store the decision for that distance. Every other coarsening is
determined from the digit. This gives 15 and 31 labels respectively
and an eight-bit exponent per site. The [schedule audit](schedules.json)
checks all permitted BF16 lanes and their admissible site exponents,
including forced coarsening by another lane. It also checks every
ring read by coordinate tag, every output coordinate and all source
visits in three full-grid programs. This separates record correctness
from address correctness. It does not execute a million convolutions.

A raster needs 2,051 records. Each of the two stripes produces
512 columns using 513 source columns and needs 1,029 ring records.
The last two columns of the first stripe overlap the next input.
Retain 315 pairs and revisit the other 709 pairs. Both sweeps use
ascending row order. Round packed capacity up to whole 256-byte
lines. Reserve six more lines for unaligned accesses, input,
accumulation, skip plus output, and scalar state. Serialize accesses
and permit local read-modify-write. Weights are immutable.
The 1,418 visits suffice. No optimal repeat count is claimed.
A live copy or a way to regenerate the source is essential to this
control and is not included in the fast store.

## Reproduction and limits

Use Python 3.12.16 and the standard library. The
[hosted job](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/51986972488)
ran the following checks from the repository root.

```sh
python -B scripts/check_taesd_receiver.py --output certificate.json
python -B scripts/audit_taesd_receiver.py --certificate certificate.json --output audit.json
python -B scripts/check_taesd_records.py --output schedules.json
```

The first two accept `--local /path/to/taesd_decoder.safetensors`.
Compare the byte digests with the receipt. The schedule checker
requires assertions enabled. Use [the workflow](../../../.github/workflows/taesd-receiver.yml)
for the pinned setup.

This is an exact decision for an independently programmable fragment.
The final RGB projection is outside the receiver. An upstream
correlation, a scale supplied before the window, a relaxed image
criterion, an additional readable tensor or fusion past the packet
boundary changes the question. No native model quality, sustained
rate, energy or new hardware requirement is inferred.
