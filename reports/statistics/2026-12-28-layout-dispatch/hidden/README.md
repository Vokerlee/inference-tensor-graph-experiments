# Which loss can more preview remove?

[Dispatch results](../README.md) · [Measured prices](../../2026-12-28-layout-lookahead/replay) ·
[All witnesses](hidden.json) · [Budget algorithm](../../../../scripts/layout_budgets.py) ·
[Independent check](../../../../scripts/layout_hidden_check.py) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52217561731)

## Decision

The controller observes precision requests but cannot tell which
of two recorded profiles applies. One profile prices the entire
route and no timing feedback is revealed. Require a single route
per word. Compare each execution to the offline optimum for that
same profile and word. Minimize the maximum difference in nanoseconds.
The planner knows both candidate price tables in advance.

| Model, threads | Shared choice | No preview | One | Two | All requests | Least preview matching all |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2, 1 | Layout | 0 | 0 | 0 | 0 | 0 |
| MobileNetV2, 2 | Layout | 0 | 0 | 0 | 0 | 0 |
| MobileNetV2, 1 | Kernel | 4,127 | 4,127 | 4,127 | 4,127 | 0 |
| MobileNetV2, 2 | Kernel | 3,054 | 3,054 | 3,054 | 3,054 | 0 |
| ResMLP, 1 | Layout | 246,135 | 208,798 | 208,798 | 208,798 | 1 |
| ResMLP, 1 | Kernel | 362,522 | 358,833 | 358,833 | 358,833 | 1 |
| ResMLP, 2 | Layout | 206,426 | 78,579 | 59,217 | 55,705 | 8 |
| ResMLP, 2 | Kernel | 323,207 | 221,528 | 214,036 | 214,036 | 2 |

The layout rows isolate the price of agreeing on a layout path. They
allow each profile to use its own cheapest implementation of each
fixed transition. The kernel rows require a common implementation too
and include alternatives that win neither profile alone. The extra
freedom of the first comparison can reduce the target loss. This may
make the target harder to match with short preview. Results after a
proven plateau follow by monotonicity.

On the two-thread ResMLP tables either known profile needs three
requests for zero loss. With hidden prices, committing to a common
layout can incur unavoidable excess even with every request known.
Waiting for two instead of zero future requests reduces the worst
loss by 147,209 ns. A further six requests save 3,512 ns. The latter
difference motivates reporting both a minimum delay and its price.
These are finite-table results. The captures do not model a population
of machines, a probability distribution or arbitrary timing noise.

## How to verify the plateau

1. Keep the two normalized offline prefix price vectors, the current
   layout and the visible mask window. A pair of budgets is feasible
   if a single deterministic policy meets both guarantees on every
   continuation. Keep only the minimal pairs of this upward-closed set.
2. At a kernel choice, take a union over alternatives after translating
   the two remaining budgets by the two immediate excess costs.
   At a new request, intersect the sets because the policy can react
   to the mask but must work for every possible mask. Subtract the
   increases in the two offline prefix minima, then the remaining
   offline minima at termination. This prices the two regrets exactly.
   There is no mixing of profiles between blocks.
3. For any one word, propagate all nondominated path costs and compute
   its best common route. This lower-bounds the worst loss even with
   full preview. For seven cases one word meets an attainable budget.
   The two-thread layout case needs a separate bound. Retain all
   prefix routes and bound each subtree using a feasible short-preview
   policy on the suffix. This covers the 8¹² words after expanding
   1,123 prefixes, with equal upper and lower bounds.
4. To test a longer horizon against that floor, first try a feasible
   policy using two future requests after the known prefix. Where
   that fails, reveal masks up to the allowed limit and consider every
   action. The test stops early only on a certificate of success or
   a set of conflicting words. Hitting a search cap is reported as open.
   The delay-eight test met the target. At delay seven, the three words
   below force 59,217 ns, matching the attainable delay-two cost.
   Thus the cost is exactly constant for delays two through seven.

```text
0 6 0 2 0 2 0 6 0 0 0 0
0 6 0 2 0 2 0 6 2 0 0 0
0 6 0 2 0 2 0 6 2 0 1 0
```

The gap can span an entire chain. Use one layout, two possible
profiles and two first actions with price pairs (0,1) and (1,0).
Every intermediate action is free. The last request permits either
{(0,2),(1,0)} or {(2,0),(0,1)}. For each profile alone no preview
is needed. With hidden prices the full-word budget is one. The two
possible endings require opposite first actions. Without the last
request the best worst loss is two.

## A two-word certificate for eight requests

Direct enumeration also tests all pairs inside the three-word set.
For the last two words the only permissible first three layouts at
a 55,705 ns budget are respectively (0,0,0) and (0,0,1).
Their first ten masks agree. With delay seven, layout three
must be chosen after observing at most ten masks, so one of these
words must exceed budget. Even on this pair alone the best achievable
worst excess is 59,217 ns. The other pairs yield 55,705 and 51,725 ns.
These checks use all complete layout paths and no policy compression.

## Reproduction

From the experiment root with Python 3.12 and no external packages,

```sh
python3 -B scripts/layout_hidden_check.py
python3 -B scripts/layout_hidden.py reports/statistics/2026-12-28-layout-lookahead/replay
```

The first command directly enumerates complete layout routes on the
recorded conflict sets. The second regenerates this directory's
`hidden.json` in the working directory. It compares all 525 horizon
choices on 175 short games with explicit play, including full preview,
and checks 500 budget intersections by Cartesian products.
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/2f7c9bed555fd0b1c6c242b8533c55f171a0c739/.github/workflows/layout-hidden.yml) ·
[Environment](environment.txt).
