# When one matrix issue can precede a dynamic activation scale

[Frozen prediction](https://github.com/Vokerlee/tensor-inference-experiments/blob/0544be3ed18e7d84586c2454b543e25b225fe26d/data/mobile-scale-20261226/README.md) ·
[Arithmetic](mobile.json) · [Issue model](issue.json) ·
[CPU check](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52011156146) ·
[Calendar](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52012156015)

**Decision.** A partial prediction using ordinary integer weights
preserves the exact dynamically quantized projection and can occupy
one otherwise idle issue. Disable it if it would simply delay the
production of the block maximum. A layout change helps under a
separate, restricted refill model. All tick counts below are issue
horizons under explicit assumptions. None are device timings.

The [activation record](../2026-12-25-activation-cut/README.md)
asks which input distinctions a final result preserves. The
[additive correction](../2026-12-26-context-service/README.md)
fails under intervening clipping. Here a shared maximum is
the late information and the integer projection itself must
be correct. This is a new model and input for the program.
The public shape was selected deliberately.

## Frozen transfer

The source is the [timm checkpoint](https://huggingface.co/timm/mobilenetv2_100.ra_in1k/tree/5afa12513b048c79b9147a5d210e9bdc50035481)
with [one image](https://github.com/scikit-image/scikit-image/blob/a160f384523ac70173d069954b7084bee79fb68e/skimage/data/astronaut.png).
The script evaluates the MobileNetV2 blocks in NHWC order using
NumPy float64, batch normalization epsilon 0.00001 and ReLU6.
Immediately before the 320 to 1280 pointwise projection it casts
through FP32 and rounds to BF16. The classifier uses the checkpoint
normalization, activation, spatial mean and dense output. This
implementation has not been compared bit for bit with timm.

For each output channel divide the absolute weight maximum by
127, then divide weights by that scale and round to nearest even.
For inputs use the smallest power of two covering the largest
magnitude in seven steps. The conventional control waits for the
final step, rounds all inputs to nearest even, evaluates all dot
products in INT64 and applies the two scales.

On each of the first 48 rows use the running prefix step. Keep
the fine digit and its one possible coarser tie decision as one
of 29 labels. Predict additional right shifts 0, 1, 2 and 3
on four disjoint groups of 64 channels. Leave 64 channels for
later. After the final step arrives, omit the correctly predicted
group. Pass the differences on the other groups and the 64
untouched final digits through the remaining issue. For a gap
of at least four the entire row rounds to zero. The last row
uses two ordinary products.

- The W8 transpose has row rank 320 modulo 65537, witnessed by
  its first 320 output columns. All 320 channels have a nonzero
  weight in every 128-output panel. These are checks on trained
  weights, not assumptions inferred from tensor shapes.
- The exhaustive check covers both signs including signed zeros
  for 33218 BF16 words of magnitude at most seven and five shift
  distances. There are 29 profiles. The largest numbers of profiles
  at one fixed digit for shifts zero through three are 2, 4, 8, 15.
- The maximum rose from 4.71875 to 13.125. The final step was two.
  Only the first prefix row needed one additional shift. All other
  prefix shifts were zero. No large shift was observed on the image.
- All 62720 integer entries and all 1000 logits agreed with waiting.
  Omitting the subtraction changed 61350 head entries. Relative
  L2 logit difference to the same BF16 input with floating weights
  and no INT4 conversion was about 6.65%. Class 422 remained first.
  This single comparison gives no dataset accuracy estimate.

## Service assumptions

The modeled integer instruction consumes up to 256 signed digits
carried in bytes, multiplying resident W8 rows for 128 outputs.
The accumulator width is 32 bits. Even 320 products of magnitudes
7 and 127 fit. Input generation must deliver one 256-byte word
and the return path must accept 512 bytes each tick, with one
additional 512-byte read for an accumulated result. Allow a common
return delay and addition on return. The calendars end at issue.
Extra stalls and any final consumer pass must be priced separately.

In the frozen independent feed, row i is ready at tick 12i.
The 48 intervals allow 576 early issues. Assume instant choice
of resident weight panels and readiness of the encoded source.
There are 480 prefix packets and ten last-row packets.

| Program | Early issues | Late issues on this trace |
|---|---:|---:|
| Wait for the maximum | 0 | 980 |
| One mixed prediction per prefix packet | 480 | 500 |
| Also finish two packets per row, balanced guesses | 576 | 476 |
| Also finish two per row at the current step | 576 | 406 |
| Complete six ordinary packets per row at the current step | 576 | 416 |
| Final step known in advance | 576 | 404 |

The wait, split and preview controls were specified in advance.
The additional assignments are schedule analysis after opening
the trace. Their counts follow from the observed exponents.
A failed direct prediction repeats both issues. An unsuccessful
extra guess after a mixed prediction still has the mixed result.
If all rows share the same initial step, balanced guesses cover
24 packets per outcome and guarantee 476 late issues. The observed
476 is not a guarantee for independently changing row exponents.
Computing four complete answers directly uses 3840 early issues,
or 2400 by sharing the mixed product. Both exceed the feed window.

With a serial producer on the same matrix engine, the preceding
960 to 320 projection takes 49 × 4 × 3 = 588 issues. With no
exposed drain, both dense waiting and the split take 1568 in
total. This excludes the rest of the inverted bottleneck.
An extra 128 idle ticks awaiting the final producer return could
instead cover 128 predictions on already ready packets, under
the resident-panel assumptions. That sensitivity is conditional.

The compact W8 matrix takes 409600 bytes. The two padded
waiting tiles per panel take 655360 bytes. One early tile and
four prearranged late alternatives per panel take 1638400 bytes.
A 256-byte padded label word per row takes 12544 bytes.
The replicated panels and label words fit in 2 MiB together without guaranteeing
instant context selection. Pending prefix outputs need 245760
bytes, up to 294912 with the extra guesses or 983040 for four
complete answers, before routing metadata. A compact matrix
with a different data path could avoid the replicated panels.

## One active weight tile

This separate design comparison was derived after the frozen
test. Lock one common step after the first 48 rows and let the
last row choose the final scale. Its observed distance is zero.
Allow one resident 256 by 128 weight tile, an unseen tail of
64 rows and one replacement of a 64-row slot. At 256 weight
bytes per exclusive tick the replacement takes 32 ticks.
Count two ordinary issues for the last row, including one
before replacement. Use the same first weights on both sides.
Earlier assignments can be mixed across candidate slots.
Compare all four scale distances, including those absent in
the trace.

| Early issues and pending slots available | One destination | Two | Four |
|---|---:|---:|---:|
| 12 and 48 | 127 | 124 | 118 |
| 48 and 48 | 118 | 106 | 82 |
| 192 and 192 | 82 | 82 | 82 |

The values are worst-case ticks after revelation for one panel.
Only the 12-tick gap follows from the independent 12-tick feed
after the lock. The other rows are conditional budgets.
Ordinary waiting takes 130 ticks. With 48 early issues, allowing
ordinary prefix loading to rewrite a second slot too improves
118 to 114. Three outcomes use the first slot and hit 16 rows
each, the fourth uses the second and hits 48 but pays 64 load
ticks. This leaves 32 ticks of margin over the indexed program.
With enough early work and storage a fixed slot already matches
the indexed program. If arbitrary address writes already exist,
the indexed program needs no additional hardware. Do not multiply
these one-panel savings by ten without proving coexistence.

## Reproduction

Use CPython 3.12.16 and the NumPy and Pillow pins in the root
requirements. The hosted runs download the two bounded files
in memory. No checkpoint is archived. From the repository root
run the following commands in a scratch directory with these
paths resolved relative to the repository.

```sh
root=$(git rev-parse --show-toplevel)
cd "$(mktemp -d)"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B "$root/scripts/mobile_scale.py"
python -B "$root/scripts/mobile_scale_calendar.py"
```

[Input code](../../../scripts/mobile_scale_input.py) ·
[Projection](../../../scripts/mobile_scale.py) ·
[Service](../../../scripts/mobile_scale_calendar.py)

Reopen if the producer exposes a measured gap, the weight store
admits another overwrite order, or a different receiver can
avoid returning the specified accumulators. The gate here
concerns exact transport of a quantized computation. It does
not justify choosing that quantizer for deployment.
