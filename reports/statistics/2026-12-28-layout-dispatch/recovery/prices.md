# Change a fixed schedule only where the price cannot increase

[Recovery guide](README.md) · [Minimum price control](cheapest.json) · [Work control](dominance.json) · [One replacement](price-check.json)

## Decision

Use this check before replacing an established precision schedule. The
controller gives one approval bit per block. A veto forces mask zero.
Approval lets the dispatcher retain the old INT8 products and possibly
add others. The controller must explicitly permit all these alternatives.

The old masks have to be legal under every veto pattern. All candidate
machines must have fixed profiles with a certified greatest recovery
language. Choose the active machine before the first block. The price
includes terminal restoration. The precision decision is common across
machines and the physical choice of kernel is local.

The result protects the price of **each** stream on **each** supplied
profile compared with the incumbent on that same stream. A later input
may generate different vetoes after a change in rounding. Check live
accuracy and time separately. A failure to find improvements under these
conditions does not rule out improvements with other masks, a different
incumbent, additional preview or a relaxed price requirement.

## Compile for your tables

The following example uses two existing profiles. Substitute a list of
games in exactly the same order as the local tables. The [small two-block
example](README.md#try-two-blocks) specifies the price representation.
Use the same bit meanings, block count and allowed actions throughout.

```sh
PYTHONPATH=scripts python -B -S - <<'PY'
from layout_portable import common, greatest, labeled
from layout_dominance import synthesize, verify
from layout_price_guard import Prices
from layout_cheapest import minimum

g = labeled()
games = [g["checked-1"], g["checked-2"]]
tables = [greatest(game)[0] for game in games]
rows = common(tables)
n = len(games[0][0])
allowed = (0, 7)
local = [Prices(game, table, (0,)*n) for game, table in zip(games, tables)]
plan = minimum(local, rows, allowed, n)["plan"]
program, _ = synthesize(games, rows, plan, allowed)
audit = verify(games, rows, plan, allowed, program)
assert audit["changed"] == audit["strict"] == 2368

# At launch use the first local dispatcher. Supply the actual vote when known.
machine = tables[0]
s = t = 0
for bit in [1]*n:
    mask, s = program[s][bit]
    kernel, t = machine.issue(t, mask)
    print(mask, kernel)
assert s is None and t is None
PY
```

With a pre-existing schedule replace the `minimum` call with its legal
mask sequence. For this demonstration the fixed optimizer minimizes the
sum of all profiled prices over all profiles and veto streams. Each prefix
carries the number of histories reaching each dispatch state and layout.
A lower bound lets the remaining decisions adapt separately to each
profile and prefix. Check 51 accounts for every pruned fixed schedule
and also enumerates the three small search spaces without pruning.

## Why the first change suffices

For a candidate prefix compute its offline cost completed with zero masks
and compare it with the identical completion of the incumbent on every
profile. If any price rises, a controller issuing only vetoes from here
would expose the failure. Reject the prefix. Also reject prefixes outside
the common menu. A surviving terminal node is viable. A nonterminal node
is viable precisely if its zero child is viable and at least one approved
superset has a viable child. This recursion is exact by backward induction.

Before the first change choose a viable proper superset whenever one
exists. After a change retain any viable continuation. Any competing
policy that changes a stream must have a first change with a viable child.
The compiled policy has already changed that stream or can change it at
that step. This argument maximizes the **set** of changed streams, with
no distributional assumption. It does not maximize the size of savings.

## Results on 12 ResMLP blocks

The primary pair comes from the two main labeled captures. The full set
includes 16 original profiles, four subsequent captures and four labeled
captures. All 4,096 binary veto streams are checked for each case. The
price control gives equal weight to all profiles and streams. A different
weighting can select a different fixed incumbent.

| Profiles | Options on approval | Legal fixed schedules | Streams changed | Immediate upper bound | Price reduction by profile |
|---|---|---:|---:|---:|---:|
| 2 | 0 or 7 | 256 | 2,368 | 2,368 | 2.98–3.22% |
| 2 | any mask | 2,377,452,288 | 0 | 0 | 0% |
| 24 | 0 or 7 | 4 | 2,368 | 2,368 | 3.89–6.67% |
| 24 | any mask | 3,472 | 2,176 | 3,536 | 1.70–3.32% |

Every reported change strictly reduced the sum of kernel and conversion
prices **on that stream on each participating profile**. The percentages
use sums over all streams including ties, separately per profile. They
are not measured speedups. The immediate bound counts streams with at
least one candidate first change that passes a zero suffix test. In the
last row testing that suffix alone overstates the opportunity by 1,360
streams. The veto and approval branches are both needed.

For the pair with partial masks the cheapest fixed schedule uses mask 6
on each approval. Adding the token product fails the immediate test at
every possible first change. Under a different objective that maximizes
nominal INT8 work, a legal policy increases work on 3,136 streams but
raises price on at least one profile on all 3,136. See checks 48 and 49.

## Verify

```sh
d=reports/statistics/2026-12-28-layout-dispatch/recovery
python -B -S scripts/layout_price_guard.py "$d/price-check.json"
python -B -S scripts/layout_dominance.py "$d/dominance.json"
python -B -S scripts/layout_cheapest.py "$d/cheapest.json"
```

Check 49 also verifies a two-layout construction of lengths 2 through 10.
Its first approval permits a cheaper layout for the rest of the chain.
After a first veto, prepositioning for a later approval conflicts with
the all-zero optimum. Only the first block can have a nonzero independent
mask. A conditional controller can serve all approvals after an initial
approval. Average INT8 blocks rise from one half to (n + 1)/4 under
uniform votes. These are constructed prices, separate from the CPU data.
