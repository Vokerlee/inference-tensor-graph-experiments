# Does free zero skipping remove the value of routing?

[Protocol](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/57cf4bfb50fafd6b84dd37b95d774fddda9587b2/data/cyclic-issue-20261231/README.md) · [Hosted verification](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52873603272) · [Checker](../../../scripts/cyclic_issue.py) · [TAESD](taesd.json) · [TAESDXL](taesdxl.json)

## Decision

Free zero skips alone cannot explain this result on the four tested
group layouts. All 20 image totals favor cyclic routing over both the
fixed-lane floor and the separate correction schedule. A wider native
digit remains faster in the model.

| Modeled ticks for ten decodes per checkpoint | TAESD | TAESDXL |
|---|---:|---:|
| Best fixed-group floor per tap with zero skips | 9,795,907 | 9,872,076 |
| Separate column corrections | 8,920,390 | 8,991,912 |
| Cyclic assignment including planning and drain | 8,628,004 | 8,681,534 |
| Wider native digit | 7,248,320 | 7,248,320 |

The reductions are 11.92% and 12.06% relative to the fixed-group
floor but only 3.28% and 3.45% relative to corrections. Of 91,440
tap schedules per model, 5,376 and 5,726 exceed the fixed-group
floor before layer startup. A floor need not be attainable.

With H extra ticks per tap, replace the cyclic totals by their
displayed values plus (H − 6) × 91,440. At H = 9 both checkpoints
still favor cyclic issue over corrections. At H = 10 both reverse.
Changing the cost of the new route can therefore matter more
than refining the earlier route selection.

## What the replay checks

[Earlier labels and independent layouts](../2026-12-31-grouped-digits/README.md)
supply exactly the same ten images on each decoder, 20 projection
layers per image, weights, quantization and 64-destination tap tiles.
Check all 20 terminal and 400 layer label digests and the per-layer
work of all four layouts. Prior integer equality covers the products.
This replay checks the assignment of the digits. It does not derive
the RGB checksum by separately emulating the routing network.

Each group has zero, one or two active digits. The fixed baseline
takes the largest group workload after free zero skipping, then the
minimum over all four arrangements at each tap. It has no merge,
queue or configuration charge. This is a lower bound. On the cyclic
route group j can use lanes j through j+4 modulo eight. Rank requests
by group, rotate, and issue the larger contributor only in lanes
left by the shorter. Keep its residual in the next pair. The checker
verifies compatibility, lane counts, mask removal and the number
of steps against max(live destinations, ceiling of active digits
divided by eight). The cache in the checker is not device storage.

The cyclic route always uses adjacent groups. Charge both routes
at least 72 ticks per tap and the same startup, scale and bias work.
Charge the cyclic route an extra 216 ticks per layer for planning
and six ticks per tap above the service interval. This assumes one
mask update per tick, independent resident weight reads, two input
records, two masked sums and one indexed write. Neither delays at
a clock target nor a hardware speedup have been measured.

## Reproduction and limits

Use [the CPU workflow](../../../.github/workflows/cyclic-issue.yml)
at `57cf4bfb50fafd6b84dd37b95d774fddda9587b2`, including its pinned inputs,
and run `python -B scripts/cyclic_issue.py`. See [environment](environment.txt)
and [CPU](cpu.txt). An [initial run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52873443153)
stopped at a terminal digest mismatch before printing the host and hashes.
After adding only those diagnostics, all comparisons passed on the
recorded host. The cause is unresolved. Keep the digest assertions.
Do not pool unmatched replays or infer portability across CPU backends.
Reopen for independently measured routing service or other mappings.
