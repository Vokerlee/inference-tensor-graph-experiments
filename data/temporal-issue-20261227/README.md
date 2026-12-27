# Matrix issue counts for two consecutive temporal outputs

Use a three-tap filter, four planes with the last two unavailable
early, and q independent potential scale replies. A matrix issue
has K products, one common result and one direction in the two
outputs. Activation codes are shared on overlap. Weight vectors
are arbitrary. Linear preparation and decoding are free in the
count. Count products involving weights, including those repeated
in another issue. There is no segmentation into subresults.

## Predictions

For C channels ordinary work takes the larger of ceil(4C/K) and
1 + ceil(3C/K) issues. A single issue can move early without
increasing this count exactly in the following cases.

- Three issues and q(3C−K) ≤ C.
- Four issues, 3g ≤ C and 2qg ≤ C with g = 3C−2K.

No second issue can move at this budget. Use a separate exact
rational construction of the three-direction bases and check the
coefficient identities for every independent response, including
the terms generated for a wrong reply. Include odd sizes,
singletons, an exhaustive small integer shape grid and both sides
of the q threshold at K = 128 and 256. Reject an incorrect sign
or missing correction. Quantify transformed widths for signed
codes bounded by 7 and signed weights bounded by 127. Do not
assume that transformed operands fit the original ports.

## Application exclusion

The [archived capture](../../reports/statistics/2026-12-01-wan-temporal-controls/wan-real-video-capture-20261201/report.json.gz)
is an existing example, not a held network. The prior
[weight screen](../../reports/statistics/2026-11-30-wan22-temporal-weights/README.md)
already reveals unusual input channels and wide internal layers.
Predict no qualifying interior pair with two actual cached
planes in the captured dense 3 × 3 × 3 calls for either K
and q = 1, 2, 4. Count channels per temporal filter at one
spatial position after direct lowering (9C), one spatial axis
transformed (3C), and both axes transformed (C).
Inspect other temporal kernels separately. Include ineligible
calls in denominators. A positive shape would only justify a
service and width check. A zero result applies to these
factorizations and calls, not arbitrary 3D algorithms.
