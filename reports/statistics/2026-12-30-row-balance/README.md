# Can extra activation formats remove a payload unit?

[Decision before measurement](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/351e94ecc6ce47552535b1e49053a30492f4ec9f/data/row-balance-20261230/README.md) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52724327233) · [Weight source](../2026-12-30-tinyvit-return/README.md)

**No, under this contract.** All six trained TinyViT-11M QKV
projections require 98 units of 256 bytes for 196 positions, even
with independently chosen channel intervals. The predicted exclusion
for groups of 32 holds. The prediction that channel-specific binary
precision would save a whole unit somewhere is **refuted by upper
bounds**, independently of the search for assignments.

## What was held constant

Use the six stage-three matrices in execution order, indices 0 to 5.
Every 768 by 256 signed W4 weight matrix matches the earlier
fingerprint. The input is an independent byte grid per channel and
position. It includes the extra signed endpoint beyond the earlier
symmetric 255-level source. The question concerns the operator on
this full input domain. The earlier image traces are not the domain.

The reference uses 16 equal intervals, each containing 16 levels.
A midpoint decoder gives maximum error 7.5 times the absolute
weight sum of each output row in code units. Keep each of these
maxima as its own bound. No fitted accuracy threshold enters.
Demanding the same worst error does not mean returning the same
value or satisfying a task metric on individual inputs.

Each channel has an independently encoded packet of 196 positions.
One row at one position uses one scalar from each packet. Intervals
are fixed over positions in the proposed assignments. A group size
of 32 ties the interval size of 32 consecutive channels. Packing
is contiguous across whole-bit channel records without further
padding. Scales common to both methods are outside this comparison.

## Savings bounds

Each entry is a lower and upper bound in **bits saved from 200,704
bits**, including the final bit rounding of each candidate record.
An equal pair is an exact decision. A binary interval menu uses
power-of-two lengths. The full menu allows any integer interval
length from one to 256 and packs all position labels per channel.

| Block | 32 tied, binary | 32 tied, full | Independent, binary | Independent, full |
|---:|---:|---:|---:|---:|
| 0 | 0–0 | 0–0 | 0–392 | 1,148–1,513 |
| 1 | 0–0 | 0–0 | 0–0 | 0–0 |
| 2 | 0–0 | 0–0 | 0–0 | 0–0 |
| 3 | 0–0 | 0–0 | 0–0 | 0–0 |
| 4 | 0–0 | 0–0 | 0–0 | 0–0 |
| 5 | 0–0 | 0–0 | 0–0 | 0–0 |

The first block is informative even without a payload reduction.
The verified nonbinary saving exceeds the binary upper bound.
It remains below the 2,048 bits needed to remove a unit. The
five other full-menu upper bounds exclude even one bit. Grouping
does not explain the lack of savings in those five blocks.

## How to audit the bounds

For interval lengths d the simultaneous error constraints are
|W|(d − 16) ≤ 0. Take the nonnegative row multipliers y in
[the archive](row-balance.json) divided by 2³². For each group G,
sum the columns of |W| in G to obtain a vector v. Compute the maximum
over its menu of

    |G| (4 − log2(ceil(256/d))) − (d − 16) yᵀv.

The sum of these maxima bounds bits saved per position. Indeed, the
sum of the subtracted penalties is nonpositive on a feasible plan.
The verifier rounds log gains upward to a multiple of 1/16384 using
integer powers and bit lengths. Multiply the bound by 196 and round
down to the next feasible whole bit or binary group increment.
The upper bound relaxes packing overhead. A candidate pays exactly
ceil(log2(ceil(256/d)^196)) bits per channel and must pass all 768
inequalities. The archive stores interval **lengths**, not bit widths.

For independent channels the full-menu upper bound also covers
arbitrary local encoders on all 196 positions. Take the largest
diameter within a label at each position plus one as its d. A
Cartesian subgrid with those strides forces distinct labels.
The row maxima can align across packets since each participating
coordinate belongs to a different packet. Apply the same bound at
each position even if those diameters differ across positions.

## Reproduction and limits

The [runner](../../../scripts/row_balance.py) obtains the six weight
matrices from the pinned [checkpoint](../../../models/tinyvit-11m/README.md).
It uses a linear solver for proposed row multipliers and rounds
fractional assignments. The [verifier](../../../scripts/row_balance_check.py)
rechecks integer inequalities and label counts. The proof of the
negative payload decision does not require optimal rounding, particular
solver tolerances or a particular successful candidate.

Run [the CPU workflow](../../../.github/workflows/row-balance.yml)
or install the [recorded environment](environment.txt) and run
`python3 -B scripts/row_balance.py` from the repository root.
To check archived certificates without resolving the optimization,
from the same root use

```sh
PYTHONPATH=scripts python3 -B - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from row_balance_check import verify
from tinyvit_return import load_network, codes, fingerprint

path = Path("reports/statistics/2026-12-30-row-balance/row-balance.json")
with TemporaryDirectory() as tmp:
    model = load_network(Path(tmp))
saved = json.loads(path.read_text())
assert len(saved["blocks"]) == 6
for block, record in zip(model.stages[2].blocks, saved["blocks"], strict=True):
    weights, _ = codes(block.attn.qkv.weight.detach(), 7)
    assert record["weight_digest"] == fingerprint(weights)
    assert len(record["cases"]) == 4
    for case in record["cases"]:
        assert verify(weights, case) == case["result"]
PY
```

This comparison says nothing about jointly encoding multiple input
channels, exploiting dependencies imposed by normalization, altering
the error metric or sharing inter-layer padding. It does not estimate
decoding overhead, throughput, speed or energy. A different contract
can make nonuniform coding useful even where these bounds are tight.
