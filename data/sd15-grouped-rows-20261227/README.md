# Native grouped rows on a latent image denoiser

[Configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/f03de327dd89b501a01da37fc5240cf4fdba85a1/unet/config.json) ·
[Tensor directory](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/f03de327dd89b501a01da37fc5240cf4fdba85a1/unet) ·
[Transformer](https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/attention.py) ·
[Prior pair exclusion](../../reports/statistics/2026-12-27-temporal-issue/README.md)

## Target and provenance

One 64 × 64 latent UNet invocation for one condition of length 77.
Read the published SD 1.5 model directory, with no weight payload
required. Freeze before processing the tensor shapes. The 320, 640
and 1280 channel widths and eight attention heads are already known.
This is a deliberately selected graph for a predicted 320-wide
projection effect. Use independent graph rules to determine token
counts, spatial transitions, head contractions and shared sources.
Account for every matrix weight and projected attention product.
Exclude elementwise and vector time from graph fractions. Preserve
the distinction between full invocations and calls with text K,V
projections cached. Do not equate any ledger with device time.

## Tests

One matrix panel uses K = 256, N = 128 and returns one sum per
output channel. Compare direct row padding with the grouped
native-weight program on learned pointwise contractions, including
linear maps. Allow common QKV and KV projections to share a panel.
Hold head products and spatial filters fixed in this comparison.
Use implicit direct convolution for the main ledger. Include
a stride-one F(2,3) spatial sensitivity, both optimistic single-pass
transforms and exact digit width costs. Avoid using a cheap wide
transform to claim the performance of a byte port.

At 320 channels and four ready rows the grouped program takes five
issues versus eight. For 640, process 256 ordinary columns and
group the last 384 in pairs. Preserve independent integer activation
codes with per-row scales applied after exact integer reconstruction.
For raw codes of magnitude ≤ 63, all differences should fit signed
bytes. At magnitude 127, force a failing direct port case and
check a lossless fallback. Use an arbitrary-weight coefficient test
or an independent integer implementation before admitting a schedule.

Charge input preparation at a stated vector rate, extra weight slots
and panel fills, bank accesses, live common results and the result
port. Bound storage against 2 MiB jointly for the two inputs and
2 MiB for results. Use the same on-chip capacity of 64 MiB with
explicit layer or panel residency. Show the effect of overlap and
state the assumptions on any independent service. Compare to a
padded competitor also allowed to hide all fills. Reject sites
without an advantage. Include a split-return alternative.

## Predictions and rejection

The 320-to-2560 feed-forward expansion should retain a positive
margin over compute-only padding even after one packed input
preparation pass at 128 elements per slot and serialized fills
of each full panel at 256 bytes per slot. The 640-to-5120
counterpart should fail this conservative test. A local margin
without a total is insufficient. Report the exact contribution
on the complete matrix ledger. Expect less than five percent
when only these conservatively winning pointwise schedules
replace padded calls, with attention by head. Five percent
is a falsifiable prediction, not a quality threshold.
Do not infer model quality from equality to specified integer
arithmetic. Stop at this graph if the practical window closes.

## Pinned tensor directory

[Archived shapes](sd15-shapes.json) · [Reader](../../scripts/sd15_shapes.py) ·
[Header retrieval](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52044403433)

Python 3.12.16 with the standard library suffices. To refresh the
directory, run `python -B scripts/sd15_shapes.py` from the repository
root and compare the emitted JSON to the archive. The script accepts
only exact ranges for the eight-byte length field and the tensor
directory. The model revision, configuration and header digests
are included. The schedule analysis reads only the archive.
