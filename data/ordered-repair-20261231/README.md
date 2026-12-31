# Do decoder products justify looking ahead before issuing a sparse correction?

[Fixed CPU recipe](../../.github/workflows/ordered-repair.yml) ·
[Arithmetic and calendar](../../scripts/ordered_repair.py) ·
[Earlier images and window rule](../../reports/statistics/2026-12-30-activation-plane-service/README.md)

## Locked comparison

Keep the ten held-out OpenCV images, two frozen TAESD variants, 20
post-ReLU convolutions, layer order, input crops and direct dyadic U4
window rounding of the earlier study. Use symmetric W4 with nearest-even
weight rounding at one absmax/7 step per output row. Recompute the
activations of the whole decoder. Every schedule must reproduce the
same integer projection, including the bias and scaling boundary in
the final comparison. Record RGB deviation from the unmodified decoder
separately. Do not select a policy by quality on different codes.

**Prediction.** Local admission with at most four pending ticks should
beat even choosing the better fixed route in hindsight per tile and tap.
Charge two additional nonoverlapped decision ticks per tile and tap
to that local choice. Require smaller total time on each checkpoint
and report losses by image. A whole-tile predictor has no case at
that same incremental cost if even unlimited pending work with full
information saves at most two further ticks on average per tile and
tap over the uncharged local rule. The two ticks price a hypothetical
two-stage setup, not device latency or a quality tolerance. Report raw
crossovers even if the prediction fails.

**Alternative.** Sparse repairs may simply move the bottleneck to bank
accesses or the join. Compare four independent column banks with four
arbitrarily addressed columns and with a serialized path. Compare against
an ordinary single-issue wide multiplier and a relaxed rearrangement
bound. If the ordering claim fails do not tune the queue, tile, threshold
or images. Stop on arithmetic or calendar mismatch.

## Interface

The unit of service is one 64-channel spatial site at one tap,
producing 64 partial sums. Keep a tap stationary over up to 64 consecutive
raster windows, with a join before changing the tap. Form U4 once per
requested window. Give every route the same zero-panel bypass, a single
U2 issue with a free output shift for exact multiples of 1, 2 or 4 whose
quotients fit, and two radix-four digits otherwise. The sparser digit by
bank time can use the side path after the first issue. No rescaling of
activations inside a window is permitted.

A bank serves one 64-entry W4 column per tick, with channel modulo four
selecting the bank. Four partial columns may be combined per tick for
one destination. Each correction is serial across its ticks and the
queue serves releases in order. Admit if the remaining work after one
mandatory tick plus the new service fits four. Otherwise issue both
digits on the matrix path. The optimistic fixed vector alternative
has **unlimited** backlog. A shared path without overlap makes any
correction of a positive length at least as expensive as the extra issue.

Charge a separate one-panel-per-tick gather and classification pass
including padding, eight ticks to load a 2 KiB kernel at 256 B/tick,
and one 64-output rescale and bias tick per spatial window after nine
taps. Assume a broadcast into the extra bank copy and simultaneous local
matrix and correction updates to distinct addresses. Price removing
that independence separately. Counts exclude other layers, pipeline
fill beyond this schedule, array area and energy. This is an analytical
interface. No measured latency, general hardware advantage or advantage
over other convolution algorithms is inferred.

## Reproduction

Use the CPU versions and pinned upstream commits in the workflow.
From the checkout run `python -B scripts/ordered_repair.py` with
the listed input files under `inputs/`. Only summaries, costs and
digests are published. Retain no checkpoint or image copies.
