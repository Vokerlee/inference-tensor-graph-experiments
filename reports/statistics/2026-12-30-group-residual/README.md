# Can exact residual sums pay for the fourth activation bit?

[Predeclared test](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/396c0c7f1161e3493099cadb1508b9df94359f68/data/group-residual-20261230/README.md) · [Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52727104380) · [Integer witnesses](group-residual.json)

**None of the six projections fits.** The original certificate
settles five cases. Block 0 falls short of its predeclared cutoff.
A separate counting argument developed after seeing that gap proves
the exclusion for block 0 as well. The original prediction of at least
55 singleton channels in each block is still unresolved for block 0.
The new argument needs only 51.

## Fixed comparison

Use every row of each of the [six frozen W4 QKV matrices](../2026-12-30-row-balance/README.md).
The source of the 256-channel vector has zero mean and a peak
magnitude of 255. Round it to the nearest odd levels from −255
through 255. The earlier full-box study used a different information
interface. Here the payload is for one position and the codes may
be accompanied by summaries spanning channels.

A four-bit midpoint reconstructs within 15 doubled units at each
coordinate. Keep 15 times each row's absolute weight sum as its
own maximum error. Three bits instead give residual radius 31.
This frees 256 bits out of 1,024 for the exact sums of the residuals
in a partition. The ordered 768 prefix bits remain in the packet.
All 768 output rows use one partition per block. The partition
is fixed before the input arrives. No particular group sizes,
placement or number of groups are assumed.

## Computed and derived bounds

The first four result columns come from the stored certificates.
A singleton is a channel alone in its group. The final column is
the stronger analytical bound derived below. The counts are lower
bounds. The two bit counts price the side field alone.

| Block | Singleton channels | Groups | Original side bits | Original exclusion | Strengthened side bits |
|---:|---:|---:|---:|---|---:|
| 0 | 51 | 52 | 238 | Open | 263 |
| 1 | 60 | 61 | 283 | Yes | 308 |
| 2 | 63 | 64 | 298 | Yes | 323 |
| 3 | 62 | 63 | 293 | Yes | 318 |
| 4 | 64 | 65 | 303 | Yes | 328 |
| 5 | 65 | 66 | 308 | Yes | 333 |

Each certificate gives nonnegative integer row and channel prices.
The verifier checks all 32,640 column pairs per block. If the prices
of any two channels sum to at most the row-weighted absolute distance
of their columns, then every nonsingleton channel pays its price.
Indeed, for a group of size g the sum of pairwise distances on one
row is at most g−1 times the sum of absolute deviations from its
median. Summing the pair inequalities gives g−1 copies of each
channel price. Divide by g−1 and sum across groups.

At fixed prefixes, assigning residuals 31 and −31 to opposite
ordered pairs of a row in each group and interchanging them
preserves the full histogram, hence all sums. The two target
values differ by twice 31 times the sum of within-group absolute
deviations from the row medians. To realize the peak constraint,
choose two positive residuals on the first input and give them
opposite extreme prefix midpoints ±224. Their signs reverse on
the second input. Give the other channels balanced midpoints ±32.
Balance unpaired residuals with ±1. With only one pair, two
unpaired channels can instead hold fixed opposite peaks. Both
inputs have total zero and an exact peak. This proves the price
test for all residual statistics that do not distinguish permutations
of residuals within a group at fixed labeled prefixes.

## Additional count after the test

The initial count holds the sum of the **rounded** codes at zero.
It gives at least 32^(k−2)/7875 distinct tuples for k groups.
Fix two opposite peaks. In each group with n remaining channels the
residual sum takes 31n+1 consecutive values of step two. At least
k−2 groups remain nonempty. The number of tuples at total zero is
maximal by symmetry and unimodality of the convolution of the
uniform counting sequences. There are 7,875 possible totals.

A sharper argument uses the certified singleton count s. Choose
any s mandatory singletons in a proposed partition and fix two
other channels at opposite peaks. Take the other 254 midpoints
to be equally many +32 and −32. At these **same labeled prefixes**
all 32^s residual tuples on the selected singletons are possible.
Their sum has magnitude at most 31s. For each such tuple, demand any
even fine-code total from −252 to 252. The remaining 254−s residuals
can attain the required remainder in steps of two, since

    31(254 − s) >= 31s + 252

for every s in the table, and the parities agree. To realize
centering before rounding, subtract the chosen total divided by
254 from every nonpeak code. The shift is strictly below one.
It leaves the codes unchanged and preserves both peaks.

The exact group sums reveal both the s residuals and the total,
because the decoder has the midpoints. Hence there are at least
253 × 32^s distinct side labels even if packed jointly. Rounding
up the logarithm gives **5s + 8 bits**. This changes neither the
computed prices nor the original prediction. It prices a larger
subset of the same legal inputs.

## Reproduction and limits

The [runner](../../../scripts/group_residual.py) stops at the first
integer witness sufficient for the original cutoff, or keeps the best
of its bounded proposals. No optimality of the price search is needed.
Use the [workflow](../../../.github/workflows/group-residual.yml)
or the [environment](environment.txt) and run
`python3 -B scripts/group_residual.py`. To verify the archived
witnesses independently of the search from the repository root, use

```sh
PYTHONPATH=scripts python3 -B - <<'PY'
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from group_residual_check import audit
from tinyvit_return import load_network, codes, fingerprint

path = Path("reports/statistics/2026-12-30-group-residual/group-residual.json")
saved = json.loads(path.read_text())
with TemporaryDirectory() as temp:
    blocks = load_network(Path(temp)).stages[2].blocks
assert len(saved["blocks"]) == 6
for block, record in zip(blocks, saved["blocks"], strict=True):
    weights, _ = codes(block.attn.qkv.weight.detach(), 7)
    assert record["weight_digest"] == fingerprint(weights)
    result = audit(weights, record)
    assert result == record["result"]
    s = result["required_singletons"]
    assert s <= 122 and 31 * (254 - s) >= 31 * s + 252
    print(s, (253 * 32**s - 1).bit_length())
PY
```

These are operator bounds for a proposed interface, not observations
of the normalization path of the deployed checkpoint. The storage
exclusion applies to exact group sums and a separate fixed prefix
field. It does not exclude transmitting approximate sums, addresses,
overlapping or signed projections, changing the partition at run time
or using a different error contract. No task accuracy or latency was
measured.
