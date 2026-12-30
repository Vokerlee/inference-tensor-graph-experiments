# Two inward reductions on one matrix return

The [staged residual schedule](../2026-12-30-staged-service/README.md)
requires a 512-byte result every tick, starting 257 ticks after issue.
Can a weight-stationary path with one hop per tick meet this interface
without carrying an early residue through a second reduction?

Two opposing 128-row reductions meet it on the specified links.
One 256-row chain takes 383 ticks including column alignment before
the endpoint under the same hop rule. Its old stipulated delay cannot
be assumed on this topology. The comparison concerns latency and
storage at full throughput. Neither path is a measured device.

## What changes

Keep the two 2 MiB stores, 64 MiB source budget, exact transforms,
bank permutation, 26 panels, 128 tiles per sweep and fixed data
ranges from the parent. Rerun its checker and require byte equality
to the committed result before testing the refined path.

Use two arms of 128 rows and 128 columns. A vector supplies one
signed byte per row. Each step moves operands east and sums toward
the center. A second eastward link per row carries weights. Two
separate 256-byte reads per tick, one from each local stream,
are required. The argument store allocation and transfers of the
parent already distinguish these streams. The two arms share an
output stage per column.

- **Spatial mode.** Fold each signed dot into a residue modulo
  65535. First add the signed upper half and unsigned lower half,
  then correct by at most one modulus. Pack the two 16-bit fields.
- **Scale modes.** Apply one gain of one or two to each dot and
  add the results. Delay as needed for the same two-stage endpoint.
  The arithmetic check covers all four pairs of gains. The replay
  does not measure a second network or its control path.

## Event checks

Launch panel p at tick S = 128p. At arm row r and column c a
product of issue i executes at i + r + c. Inject the 256 weights
for column c at S − 128 + c, delay each byte by its row index,
then move it c steps. Thus the local write occurs at
S − 128 + r + 2c. The old panel in that slot last used the cell
at S − 129 + r + c. The new one first uses it at S + r + c.
Margins are 1 + c and 128 − c ticks, both strictly positive.
The two contexts permit a write to one and use of the other.

The [replay](inward-reductions.json) advances four consecutive
panels, including two reuses, with deterministic arithmetic
probes. It checks every partial identity, coefficient, dot and
aligned output against direct computation over 16,777,216
products. Origin, issue and timing identifiers are for checking
only. A separate exact test covers all 4,129,025 signed values
in the symmetric 128-product envelope with operand peak 127.
All comparisons use integers with zero tolerance.

| Control | Result |
|---|---|
| Two contexts, correct delays | Both write margins reach one tick |
| One context with this refill order | Every column conflicts with the preceding panel |
| Remove row delay on weights only | At relative tick 128, row 127 of arm 0, column 0 reads panel 2 instead of 0 |
| Keep the scalar links in one 256-row direction | 256 + 127 ticks before the endpoint |
| Inward reductions | 128 + 127 + 2 = 257 ticks through the endpoint |

The delay identity repeats at every panel and for either context.
The parent checker covers all 319,488 record transfers, while
the per-cell numerical replay covers 512 issued vectors. These
are different scopes. The old exclusive finish of 330,006 ticks
therefore applies under the stipulated service assumptions. It
beats the independent staged bound of 331,776, with no conclusion
against the unrestricted fused bound of 276,480.

## Storage outside the local SRAM counts

| Payload in registered links | Bytes |
|---|---:|
| Row delay for activations | 16,256 |
| Row delay for weights | 16,256 |
| Eastward activation links | 32,512 |
| Eastward weight links | 32,512 |
| Vertical partial links between cells, 32 bits | 130,048 |
| Alignment after the column endpoints | 32,512 |

A single 256-row chain needs 32,640 bytes of row delay per
stream under the same explicit shift-register layout. The
two-context weights are already in the parent budget. These link
counts omit the two incoming partial registers per endpoint,
intermediate endpoint results, control, identities for mode
selection, wiring and physical implementation. No claim about
energy, frequency, model quality or silicon area follows.
Reopen if the loading wires are shared, dependencies take more
than one tick, or the end of one arm cannot reach the join directly.

## Reproduce

From the repository root using Python 3.12.16 with assertions
enabled, no third-party packages or downloaded data are required.

```sh
python -B scripts/verify_staged_service.py
python -B scripts/inward_reductions.py
cmp inward-reductions.json reports/statistics/2026-12-30-inward-reductions/inward-reductions.json
```

[Checker](../../../scripts/inward_reductions.py) ·
[Hosted replay](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52756531959)
