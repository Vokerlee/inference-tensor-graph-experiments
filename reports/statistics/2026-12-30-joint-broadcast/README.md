# Sharing an output assignment across input channels

[Prediction and procedure](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/dc1d607e63db86bf113c4a82c488d444f540bc2f/data/joint-broadcast-20261230/README.md) ·
[Stored certificate](joint-broadcast.json) ·
[Hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52710981374) ·
[Operator](../../../models/swin2sr-classical-x2/README.md)

## Decision

The proposed test does **not** exclude full-rate service on a 256-slot
broadcast. It gives a necessary integer width of 226. The
[previous independent prices](../2026-12-30-swin2sr-broadcast/README.md)
already require at least 228 after rounding up. Keep 228 when both are
available. Neither number is a construction. For two issues serving
each reader exactly once, the earlier lower bound of 536 total slots
still excludes a budget of 512.

## One allocation per issue

Keep the same signed W4 coefficients, A4 input box and exact integer
sums on independent blocks. Every issue supplies 128 scalar messages.
The 256 output readers must each receive one message per valid site
on average over the two issues per site. This follows from full use of
the return lanes and the rank of the shifted nonzero filters. Repeated
assignments within an issue and arbitrary linear spatial reconstruction
per reader are allowed. Each broadcast feature belongs to one input
channel. A scalar cannot serve multiple readers.

Each channel has rank r, the dimension of its feature responses on unit
probes with the zero response removed. Every reader with d messages
needs rank at least d in each channel where its filter is nonzero.
A width of at most 320 therefore caps d by 320 divided by that reader's
active channel count, rounded down.

The earlier certificate assigns factor weight a to each channel-reader
pair. If d messages use that pair, count at least 2^d − 1 nonzero
binary vectors instead of just d in the incidence proof. At rank at
most t this costs at most 10 (2^t − 1) in total over readers. For one
or two channels sum these constraints, impose d ≤ t where active, and
minimize over the same 128 lane assignments. We round weights down to
thousandths for this test alone. Increments double with each extra lane,
so the 128 cheapest available increments minimize the relaxed sum.
The checker reconstructs a prefix-feasible assignment independently
with a heap.

## What the graph retains

Vertices are channels that pass individually. An edge indicates that
the summed pair constraint passes. Channels actually at or below t in
one issue must form a clique. A proper coloring bounds its size.

| Rank threshold t | Eligible channels | Surviving pairs | Colors used | Extra capacity per color |
|---:|---:|---:|---:|---:|
| 0 | 6 | 0 | 1 | 171 |
| 1 | 26 | 20 | 4 | 161 |
| 2 | 52 | 586 | 25 | 141 |
| 3 | 64 | 1736 | 51 | 101 |

At t = 3, 1736 of 2016 pairs survive. Each can use a different assignment
to pass the test. A coloring bounds the size of a clique even if no single
assignment witnesses it. We also replace the earlier channel-specific
prices by one envelope. These relaxations prevent an inference that
coupling itself weakens the original bound.

## Exact calculation

For a channel the linear demand A = sum of a d is at most
min(512, 10 (2^r − 1)). The line 150 + 181 (r − 4) covers this at every
integer rank of at least four. Add the table's last column for **each**
threshold t with r ≤ t. The checker verifies the envelope through rank
320. Over 64 channels the added capacity is at most 9491 per issue.
The unrounded distinct degree demand is 27053 per site, so at width K

```
27053 ≤ 2 (64 × 150 + 9491 + 181 (K − 256)).
```

This requires K ≥ 226. Widths above 320 already satisfy the bound.
The claim concerns feasibility at saturation. It has no implication
for image quality, clocks or a deployed accelerator.

## Replay

From the repository root in CPython 3.12.16 use the
[workflow](../../../.github/workflows/joint-broadcast.yml) or run

```sh
python -m pip install numpy==2.5.4
python -B scripts/joint_broadcast.py --replay reports/statistics/2026-12-30-joint-broadcast/joint-broadcast.json
```

The [checker](../../../scripts/joint_broadcast.py) verifies the archived
bytes by SHA-256, reconstructs the factor weights and checks each channel
degree against its predecessor. It recomputes all single minima, edges,
color assignments and integer bounds. No model is downloaded. Null entries
in the single minima array indicate insufficient slots. Null colors
mark excluded vertices. Reopen only for a constructive plan or a bound
that enforces a common witness beyond independent pair tests.
