# A dense conditioned convolution from raw reads to signed bytes

Do the [prepared strip results](../2026-12-30-strip-service/README.md)
survive real addressing, local activation conversion and a late
conditioning input? Replace the independent requests by one contiguous
258 by 258 array of 128-channel signed sites. The 256 by 256 output
has no spatial gaps. Adjacent windows overlap in both dimensions.
The filters are shared. This is a designed graph with synthetic
inputs, not an observation of the deployment frequency of the graph.

## Result

The [replay](../../../scripts/conditioned_image.py) ends in 154,874
model ticks, 8,966 below the external local-program issue threshold
of 163,840. A converter serializing the same conversion stream at
128 values per tick would require 294,912 ticks alone. This negative
control keeps rereads fixed. It does not exclude caching, forwarding
or computing a different representation.

| Quantity | Value | Interpretation |
|---|---:|---|
| Distinct aligned input words | 33,282 | Two adjacent 128-byte sites per word |
| Input word visits | 147,456 | 18 per pair, reusing no earlier raw reads |
| Output records | 65,536 | One 128-byte record per output site |
| Scales 1, 2, 4, 8 | 4,096 strips each | Deliberate marker pattern, not a histogram of trained activations |
| Maximum pending tag pairs | 276 | Each pair carries two 2-bit scale indices |
| Argument / result stores | 2,039,808 / 1,853,952 bytes | Includes the original reserves and 512 tag bytes |
| Shared store | 17,498,752 bytes | Input, output, transformed weight set and one conditioning vector |

## Graph and comparison

Each run of four outputs has its own 3 by 6 input window. For
integer activations of magnitude at most 48, choose the first
step g in 1, 2, 4, 8 with peak at most 7g. Divide by g, round to
nearest even and clip to ±6. Multiply the exact integer convolution
by its own step after reconstruction. Add one signed byte per output
channel, divide by 128, round to nearest even and clip to signed
bytes. The conditioning input is broadcast across spatial sites.
It reaches the final reader only.

The threshold charges ten matrix issues per strip for fixed programs
with one linear output direction per returned sum, valid for every
admitted image, filter and conditioning byte. Activation fields
may depend nonlinearly on one coded window and its scale. Whole
issues can hold fields from many windows. The paired program instead
mixes two coded windows in individual activation fields. The checker
verifies the observation conditions and schedule. It does not prove
the imported mathematical bound or compare specialized filters.

## Changes to the timetable

The original 2,433 ticks before acquisition include one initial
tick, now used to read the conditioning vector. The same 18 panels
and matrix schedule are reused. The first pair begins at row
zero and horizontal position zero. A pair advances eight sites,
using three aligned words per input row per strip. The last of the
32 pairs per output row reaches input column 257. Each pair starts
18 ticks after its predecessor.

| Relative tick | Path for one pair |
|---|---|
| 0–17 | Read 18 aligned words into one of three staging banks. Compare absolute values with 7, 14 and 28. |
| 28 | Both tags are ready after a comparison, eight binary reduction stages, a running OR and priority encoding. Reset the running state every nine words. |
| 36–53 | Read from an older bank while filling the next one. Use a two-stage converter accepting 256 values per tick. |
| 38 | Begin the unchanged paired program with converted arguments. |
| 4,992 | Fetch the stored tags. The write and read phases of the one-access tag buffer differ. |
| 4,993–5,000 | Apply the appropriate step and add the conditioning byte on a 128-element stage. |
| 4,995–5,002 | Store signed bytes after rounding and clipping on a second stage. |

The packed 17-record sink of the earlier problem is replaced by eight
records. The net increase is 31 ticks per cold run. The new input
allowances are three 4,608-byte banks and 8,192 bytes for comparison
flags, current scales, conversion and control. The output adds 512
bytes of tags and 8,192 bytes for conditioning, fixed shifts, rounding
and controls. The hardware assumptions include concurrent input,
output and local weight streams, the fixed vector pipeline and
independent staging banks. The count excludes physical clock rate,
area and energy.

## What was checked

The numerical pattern replicates one nonconstant channel into all
128 channels with an explicitly specified signed filter. Adjacent
strips deliberately have different steps. For every position the
paired arithmetic is compared with direct cross-correlation and
three conditioning values, with zero allowed mismatch. Equality
for general operands relies on the earlier bilinear identities.
There are 104 signed tie tests. Step four and step eight have no
common fine cut. Removing step eight leaves a cut between two and
three. Fixing the byte at zero hides every unit filter probe.

This is a new check of changed stages using the previous internal
timing artifact by digest. It does not replay matrix cells on every
new sample. Numerical correctness, queue occupancy and the final
address set are checked separately. No network quality result or
measured device performance is implied.

## Reproduce

From the repository root with Python 3.12.16 and assertions enabled,
no weights, datasets or third-party packages are needed.

```sh
python -B scripts/conditioned_image.py
cmp conditioned-image.json reports/statistics/2026-12-30-conditioned-image/conditioned-image.json
```

[Hosted check](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52776401067) ·
[Result and digest](conditioned-image.json) ·
[Parent](../2026-12-30-strip-service/strip-service.json)
