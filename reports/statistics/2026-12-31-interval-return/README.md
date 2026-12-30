# Which sums should cross a 256-byte local return?

[Predictions](../../../data/interval-return-20261231/README.md) ·
[Checker](../../../scripts/verify_interval_return.py) · [Results](interval-return.json)

## Decision

Move the part of the spatial inverse that adds terms at the same
pixel ahead of the result bank. Keep the four signed combinations
at the consumer. On the [same layer and input](../2026-12-30-square-service/README.md)
this supports one matrix issue per tick with a 256-byte result
write. It costs two private 512-byte scratch accesses per active
tick, one read and one write in separate banks. A design with
only the narrow link and no local state does not implement this
schedule.

| Path | Local result write | Private scratch | Layer ticks or bound |
|---|---:|---:|---:|
| Original shifted pair | 512 B | none added | 134,715 |
| Same whole pair through 256 B | 256 B | none added | at least 262,144 |
| Clockwise partial inverse | 256 B | 64 KiB | 134,851 |
| Full inverse before the link | 256 B in bursts | 128 KiB | 134,981 |
| Archived [strip schedule](../2026-12-30-weight-arrivals/README.md) | prior resources | prior layout | 152,570 |
| Nine issues per four pixels | free output | unrestricted | at least 147,456 |

The two narrow programs deliver the same 8,388,608 bytes as the
original square and agree with direct convolution before scale
restoration. Their 130-tick difference is not the reason to choose
one. The partial inverse uses half the private state and half its
port width. The full inverse halves result traffic again. The strip
uses a different scale partition at the same error requirement.
The nine-issue bound applies only to programs requiring that many
issues. This is a modeled layer result, not a measured device or
whole-model acceleration.

## What changes in the graph

Keep the same 17+15 unpacking and the same eight pairs of transform
indices. Number the 4 by 4 transform plane in row order from zero.
Visit the corners clockwise, starting with the upper left. Interleave
each corner with the edge that follows it.

| Pixel | Central product and corner | Outgoing edge products |
|---|---|---|
| Upper left | 5, 0 | 1, 2 |
| Upper right | 6, 3 | 7, 11 |
| Lower right | 10, 15 | 13, 14 |
| Lower left | 9, 12 | 4, 8 |

Each center term supplies a signed pattern across the four pixels.
Each endpoint term belongs to one pixel. An edge contributes a sum
and a difference at its endpoints. Fold one endpoint as soon as its
last term arrives. Keep the first corner open until the closing edge.
A 16-bit residue modulo 65535 supports exact division by two by
cyclic rotation. Centered lifting requires magnitude at most 32767.
All ten [bank bounds](../2026-12-30-square-return/README.md) pass
at peak six. The largest certified magnitude is 16,518. The
conditioning bias, scale and final rounding follow the lift.

## Why the order matters

Consider the stronger interface with two freely chosen residues
at each arrival and all four residues required at the sink.
On a group boundary, all information from the preceding interval
must have been transmitted or still be in the sender. The original
first two and last two panels each span four directions over
each prime factor of 65535. Four panels around a boundary therefore
carry eight independent directions. Service takes away four words.
In the clockwise order the first two and last two panels each span
three directions. Two panels across the boundary already force the
remaining two words. Accounting for the unused 16-bit code still
requires 131,072 and 65,536 whole bytes, respectively.

The actual shifted products are tied by their inputs and bounded
by the weights. The program still works. The optimality claim on
the larger domain does not transfer to the trained layer.

## Timeline and charged resources

Reuse the cold preload, two alternating weight contexts, raw read
schedule, scale rule, bank transpose and issue timings from the
original square. Relabel the weight panels and the matching argument
addresses by the same permutation. Nothing moves twice at the input.
Tick 2,604 is the first aligned pair. Each group consists of eight
panels, each panel covers 128 tiles and each tick handles 128 columns.

* Unpack and correct the signed carry, fold the signed residues,
  form the edge sum and difference, and normalize. Fixed rotations
  implement division. Read a scratch row at offset 5. The partial
  version combines up to two pairs of words in parallel, normalizes,
  then writes at offset 8. The full version admits two successive
  modular stages with up to four lanes per column and writes at
  offset 10. The register file is indexed by tile parity so the
  overlapping read and write address different single-port banks.
* In the partial version, the first useful word follows one panel
  later. Emit eight consecutive panels, the closing pixel of this
  group at the first event of the next. Drain one panel. In the full
  version the last center makes one right pixel final, the last edge
  releases the other, and the next two panels release the left pair.
  Drain two panels. Only finished pixel residues cross this link.
* After a complete burst, read the alternate result bank in tile
  order. The partial sink has four modular lanes per column to form
  the two levels of signed sums and add the four pixels. It has
  eight ticks between tiles and the final input is available at
  offset 7. Allow six ticks for these three stages and one for the
  lift. Both paths use the scale tag at offset 15 and start four
  byte-vector stores at offset 19. The checker verifies access
  conflicts, queue lifetimes and word order. Pipeline depths are
  assumptions, not circuit timing.

| Quantity | Partial | Full |
|---|---:|---:|
| First write / gather / store | 2740 / 3764 / 3783 | 3382 / 3894 / 3913 |
| Peak live tags | 326 | 343 |
| Local result-bank traffic, writes only | 32 MiB | 16 MiB |
| Scratch bandwidth per direction | 512 B/tick | 1024 B/tick |
| Reserved result storage including scratch and 128 KiB overhead | 720,896 B | 524,288 B |

The smaller scratch is not the smaller total memory. More returned
terms require larger transpose banks. The unchanged arguments use
1,114,112 bytes and shared storage uses 17,171,072 bytes. This fits
the two 2 MiB local allowances and 64 MiB shared allowance.

## Reversals and controls

A one-tick earlier gather conflicts with the final burst write.
One scratch bank cannot sustain both dense accesses. Serializing
them costs at least 262,144 ticks on this trace. A converter
limited to 128 entries per tick has the same floor. That statement
allows no reuse of previously converted data. A smaller register
update or a new staging schedule needs a fresh resource comparison.
Ordinary shifts in place of modular rotation change 6,269,015 final
bytes. The observed spatial peak of 1,762 on this designed image
does not replace the bank-wise range certificate.

## Reproduction

Use the [merged checker](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/145ea842df0fadb82bc37cdb3c24626f22cb79c0)
with the [hosted workflow](../../../.github/workflows/interval-return.yml).
Run `python -B scripts/verify_interval_return.py` from the root with
assertions enabled, Python 3.12.16 and NumPy 2.5.4. The parent replay,
archived bank digests and the exact ranged transfer weights are
checked. The operator input is generated once from the archived seed.
This is a transfer of an execution rule to a known case. There is no
new model sample. [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52854103913)
produced `interval-return.json` with SHA-256
`93462542356d164dacd49adc86c0df32a84be686cb9656dc78c1a842117b519d`.
