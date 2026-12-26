# A pointwise expansion absorbs a shared update on the channel cut

[Prediction before the expansion read](https://github.com/Vokerlee/tensor-inference-experiments/blob/06685a8152411f20a54d9159fa80388a2e642210/data/context-expansion-20261226/README.md) ·
[Certificate](expansion.json) · [Hosted check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52001522613)

The [preceding check](../2026-12-26-global-context-cut/README.md)
stopped at a global context update. Keep its checkpoint, operator
input and 4096 positions. Continue through the next trained
pointwise expansion, before normalization. Hold out this tensor
within the same network. The finite arithmetic below is a separate
integer deployment contract. The previous binary input family
and its BF16 output comparison are not reused as a baseline.

## Rank result

The 65,536-byte range beginning at offset 8,417,410 matched the
frozen shape, type and name. The first 128 output rows view the
last 32 input channels across the cut. The last 128 rows view the
first 32. The following determinants use the original rows in the
order listed in the certificate and the listed column halves.
Reducing exact dyadics modulo 65537 is legal because their
denominators are powers of two. Nonzero residues prove full
column rank over the reals.

| Coefficients | First output half | Last output half |
|---|---:|---:|
| FP32 viewed as exact dyadics | 18017 | 52088 |
| Per-row signed W8, ties to even | 26500 | 55454 |

The high-accuracy bit coefficient for the real graph lies in
[262080, 262144]. Fix one reference position. Differences at a
receiver remove the entire common update. With its own inputs
known, a fixed left inverse recovers the other half everywhere
else to within a constant times the output error. Packing a grid
with sufficiently separated entries gives the lower coefficient.
Exchanging all channels to the required precision gives the upper
one by bounded local Lipschitz continuity on the input box.

## Finite decision

Both sites initially own 32 channels of every position. Each
unsigned activation code is free to vary. Apply the W8 projection
to the sum of an input and a spatially constant signed byte
update in the same units without clipping. Require the exact
integer accumulators. The maximum absolute value is bounded by
1,162,304 at A4 and 3,113,024 at A8, both exactly representable
in FP32. Count data-bearing control in the same 256-byte link
as payload. Parameters are public.

| Code | Channel minimum, with or without update | Token lower | Token construction | W8 replication if absent |
|---|---:|---:|---:|---:|
| A4 | 512 | 256 | 258 | 64 |
| A8 | 1024 | 512 | 515 | 64 |

For channel outputs each site owes 128 rows per position.
Fix one reference position to zero. At fixed local input,
two distinct remote arrays give different projected differences
by the minor test. In an interactive protocol a transcript class
is a rectangle of input pairs. Neither factor can contain two
arrays. Thus at least 2 × 4095 × 32 × a bits are necessary for
a-bit codes. Rounding the total up to 2048-bit transfers already
matches sending the two complete halves once. After exchange each
site can compute the whole update and its output rows. Setting
the update to zero gives the same minimum.

For token outputs each site owes all rows on 2048 positions.
Vary only the channels held remotely for each of those positions,
fixing one reference per half. The same argument uses 2047
positions per direction. Swap the missing channels once, then
compute a local weight sum and 64 weighted sums for positive
16-bit integer weights computed independently at each position.
One site sends these partial sums in 2011 or 2267 bits. The
other returns a 512-bit update. This realizes any specified
signed-byte function of the combined sums. The same rule is
allowed in the channel construction. This finite program does
not reproduce the released floating-point softmax.

W8 row owners can exchange 8192 bytes each to host both halves
for the token program. This is a sufficient replication cost,
with other public parameters already resident. The final owners
differ. A direct return of the token results to the channel
owners costs 8192 additional transfers of INT32 entries. That
is a control, not a lower bound. If channel outputs are mandatory,
the channel lower bound applies to the whole program including
any internal change of layout.

## Replay and limits

Use Python 3.12.16 and the standard library. Run from the repository root.

```sh
python3 -B scripts/check_context_expansion.py --output expansion.json
cmp expansion.json reports/statistics/2026-12-26-context-expansion/expansion.json
```

The [script](../../../scripts/check_context_expansion.py) uses the
[pinned source](../../../scripts/global_context_source.py).
Pass `--weights path/to/model.safetensors` for offline replay.
No activation capture, trained accuracy, local cost, downstream
requantization or device timing is inferred. Revisit when the
consumer fixes a different output partition, restricts the code
alphabet or discards distinctions after this accumulator.
