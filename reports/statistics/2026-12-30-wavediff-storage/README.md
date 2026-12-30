# Which Haar detail stack fits a 2 MiB reservation?

[Prediction](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/355ef51db3bd4fafcd0315c7793f69f6c41f693d/data/wavediff-storage-20261230/README.md) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52732244376) · [All layouts](wavediff-storage.json) · [Source and scope](../../../models/wavediff/README.md)

**A pair of 11-bit ranks fits in 21 bits and reaches the row-aligned
storage minimum at the largest internal resolution.** A simpler
11-bit field also fits the reservation if rows can share transfer
units and the inverse table is elsewhere. All main layouts recover
the exact same three four-bit midpoint labels.

## Common contract

This starts a generator comparison. The [group-sum test](../2026-12-30-group-residual/README.md)
priced a later repair of independent channel labels. Here the encoder
sees four samples together. Three Haar details are retained until a
grouped convolution, while the coarse component continues separately.
The weights, inputs and tolerances from the earlier test are not reused.

Use every test command in the pinned WaveDiff run script that selects
its wavelet generator with frequency skips enabled. Reduce the batch
to one, preserve the source order, retain all detail triples and do
not replay the producer. The reported counts cover one generator call.
Use a hypothetical 2 MiB allocation from a 64 MiB pool. Each transfer
unit has 256 bytes. Include a separate 16-bit scale per 64 triples at
one location and pad each packet of 64 to whole bytes. No other data
occupy this allocation unless explicitly added. This is a layout
comparison, not a claim about a fixed accelerator bank.

The source is a real four-sample box scaled to [−1, 1]. Each
unnormalized detail lies in [−4, 4]. Use 16 equal midpoint cells and
break ties inwards, choosing positive at zero. The absolute error
is at most 1/4 per detail in normalized units. Packing error relative
to those labels is exactly zero. The [record theorem](https://github.com/Vokerlee/edge-ai-inference-codesign-phd/blob/62a0fb62/notes/core/how-many-bits-must-cross-a-haar-detail-skip.pdf)
derives the legal triples. The independent enumeration here uses
rounding cell endpoints. It finds 1,232 midpoint triples, 847 for a
signed zero-preserving grid with inward ties and 1,035 for that
signed grid with even ties. The latter two have a different error
budget of 2/7 and are separate controls.

## Stack reconstruction

The last encoder push leaves all saved details live. Count the
ordinary feature stack separately after the final encoder level.
For one aligned row per access and a 16-bit scale field the counts are

| Test command | Internal side | Live triples | Plain units | Single units | Pair units | Ordinary skip bytes at BF16 |
|---|---:|---:|---:|---:|---:|---:|
| STL10 | 32 | 53,248 | 340 | 312 | 288 | 1,236,992 |
| CelebA 256 and LSUN, each | 128 | 434,176 | 2,664 | 2,448 | 2,336 | 9,977,856 |
| CelebA 512 and 1024, each | 256 | 1,490,944 | 8,984 | 8,256 | 7,880 | 35,291,136 |

The 1024 configuration uses patch size two on a 512 grid. Only
three geometries occur. At side 256 the five saved levels have
(side, channels) equal to (128, 64), (64, 64), (32, 128),
(16, 128) and (8, 256). Smaller configurations already fit without
coding. Even the largest ordinary BF16 stack plus plain detail
fields fits in 64 MiB without other allocations. We cannot infer
a spill to external memory from the 2 MiB threshold alone.

## Alignment and access

A strip starts at a transfer boundary. Rows in one strip are adjacent.
The first read count streams every occupied unit once. The second
starts each row afresh, with no shared unit retained between rows.
A split code straddles a unit boundary. The granularity of one code
varies from one triple to 64, so that count is not an operation count.

| Format | Rows per strip | Units streamed | Units with row restarts | Bytes free in 2 MiB | Split codes |
|---|---:|---:|---:|---:|---:|
| Three fields of four bits | 1 | 8,984 | 8,984 | −202,752 | 5,968 |
| One 11-bit rank | 1 | 8,256 | 8,256 | −16,384 | 7,280 |
| One 11-bit rank | 2 | 8,196 | 8,256 | −1,024 | 7,280 |
| One 11-bit rank | 4 | 8,190 | 8,256 | 512 | 7,280 |
| One 21-bit pair | 1 | 7,880 | 7,880 | 79,872 | 7,280 |
| One 21-bit pair | 4 | 7,826 | 7,892 | 93,696 | 7,280 |
| Base 1,232 word over 64 triples | 1 | 7,880 | 7,880 | 79,872 | 7,136 |
| Base 1,232 word over 64 triples | Entire level | 7,735 | 7,892 | 116,992 | 7,462 |

If the scale is already stored elsewhere the row-aligned single
rank takes 8,008 units. A 4 KiB inverse table in this reservation
eliminates the four-row single-rank fit with scales. One such
table for the pair layout leaves 75,776 bytes with single-row
alignment. Its replication and throughput have not been priced.

## Decoder and optimality

Rank the legal triples. When both ranks are below 1,024, send a
zero and two ten-bit fields. Otherwise a two-bit tag selects a
rank at least 1,024. Encode its excess in eight bits and the other
rank in eleven. This also handles two large ranks. The [audit](../../../scripts/haar_records.py)
round-trips 1,638,400 ordered pairs over the full supported square
of size 1,280 by 1,280. Decoding uses masks, shifts and selection,
then two ordinary inverse lookups. A 21-bit-addressed table is
unnecessary.

The following proof was derived after the layout check. At fixed
scale the three possible row lengths are 8,192, 4,096 and 2,048
triples. All legal triples combine independently. In particular,
each four-sample block can be shifted until its maximum reaches
one without changing the details, so even an exact peak of one
can be shared. Since 1,232^4 exceeds 2^41, arbitrary lossless
packing needs strictly more than 10.25 bits per triple. The
separate scale costs 0.25 more. Rounding the resulting strict
row bounds up to 2,048-bit units requires at least 43, 22 and 11
units respectively. The pair code meets all three, including
the scales. This is optimal for independently aligned fixed
rows over the full legal domain. Sharing units across rows,
omitting the separate header, or changing the quantizer changes
the problem.

The level-wise search can pair only the second level and use
single ranks elsewhere. That uses 262,144 paired triples and
exactly 8,192 units. This minimum applies only to one format
per level. The inverse table must then be outside the reservation.

## Replay

From the repository root with [the recorded Python](environment.txt)
and the standard library, run `python3 -B scripts/wavediff_storage.py`.
Compare the resulting JSON byte for byte with this directory.
Use `--source /path/to/WaveDiff` for offline replay at the pinned
revision. Otherwise the [reader](../../../scripts/wavediff_source.py)
downloads four source files, checks their hashes and reads commands
as data. No upstream code executes. The [workflow](../../../.github/workflows/wavediff-storage.yml)
runs the same checks. The [layout counter](../../../scripts/wavediff_storage.py)
includes all scale, strip, code and shared-table controls.

A floating-point transform can move a label across a boundary.
The packing guarantee requires the exact source contract or an
explicit fallback for an out-of-domain tuple. The comparison does
not measure model quality, transform throughput, physical SRAM
ports or end-to-end inference time.
