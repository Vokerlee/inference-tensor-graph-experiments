# Transition prices and precision requests

[Dispatch results](../README.md) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52300311224) · [Queue recurrence](../../../../scripts/layout_price_horizon.py) · [Local certificate](../../../../scripts/layout_local_prices.py) · [Offline check](../../../../scripts/layout_price_check.py)

A dispatcher may have the price tables of operators whose precision
requests are still unknown. We ask how many such tables it needs to
issue every decision as early as a dispatcher knowing the full profile.
This uses the eight original profiles and 24 later captures, with each
one held fixed throughout its own run. No further timing is involved.

## Decision rule

After request j and with k extra price tables, keep a cheapest prefix
to every reachable exit through j+k for every possible intervening
word. Preserve ties. If j+k reaches the end, include restoration and
keep a global minimum instead. At k=0 this permits a release whenever
the shortest paths have a common optimal prefix, allowing the best
choice of backpointers. This is a comparator based on
[online Viterbi coalescence](https://arxiv.org/abs/0704.0062).
It does not reproduce the original software.

For two layouts use the smallest and largest downstream price
difference. Where future prices are unavailable, force each reachable
exit separately with a penalty exceeding the sum of all price ranges.
A difference strictly between the two extremes leaves a decision
unresolved. Its delay extends through consecutive steps with distinct
unique minimizing parents. At each read the queue length is therefore
zero or the same positive length for every depth. The required depth
for a word is the largest of the first matching depths over its reads.

## Full-word counts

In [horizon.json](horizon.json), `required` counts complete words by
minimum k. The arrays `peak` and `waiting` run from k=0 to k=n−1.
They give the largest delay in requests and the sum of the queue sizes
over all reads of all words, respectively. Neither represents seconds
or traffic frequencies.

| Profile | Peak at k=0 | Peak with full prices | Words matching every read at k=0 | All words |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2, each original profile | 1 | 0 | 131,072 | 4,294,967,296 |
| ResMLP 1 A | 1 | 0 | 33,554,432 | 68,719,476,736 |
| ResMLP 1 B | 1 | 1 | 41,943,040 | 68,719,476,736 |
| ResMLP 2 A | 4 | 3 | 290,816,000 | 68,719,476,736 |
| ResMLP 2 B | 4 | 3 | 264,335,360 | 68,719,476,736 |

Exactly one future price table sufficed on every profile. For example
ResMLP 1 B has the same maximum wait with either rule but almost all
words experience an additional wait somewhere with no future prices.
For unrestricted chains one free initial choice, positive switching
cost and a final preference can require all n−1 remaining price tables.

## Dependence on the rest of the graph

[local.json](local.json) counts prefixes at each proper cut, without
multiplying by suffix counts. Hold the prefix prices and the next
transition table fixed. Subsequent tables and the restoration cost
may vary freely. The suffix request set is independent of the next
request. The rule has three decisive outcomes.

- `single` means only one current layout is reachable.
- `release` means one current layout preserves a cheapest route
  to every next exit for every next request. The runtime can select
  it without knowing subsequent prices.
- `wait` means no downstream price difference makes either current
  layout optimal for all next requests. To check a candidate layout,
  intersect the half-lines comparing its best route with every
  opposing exit. Two empty intersections force a wait for **every**
  downstream table sequence, including an arbitrary restoration cost.

The remaining case would be a decision that cannot be certified this
way. A single block carrying both layouts without mixing them can
exhibit it. All 32 captures have zero such prefixes, even when the
last unread table is tested without its known restoration. The claim
holds separately at each recorded prefix. Changing prices in that
prefix or its next table requires a fresh check.

## Verification

Run the following command at the experiment root or use check 33 in
the layout archive.

```sh
python3 -B -S scripts/layout_price_check.py \
    reports/statistics/2026-12-28-layout-dispatch/backlog/horizon.json \
    reports/statistics/2026-12-28-layout-dispatch/backlog/local.json
```

The check replays all words by prefix aggregation. Independent path
enumeration covers 120 small games with ties and missing exits.
A further 1,000 one-step games compare the half-line intersection
with exhaustive integer premiums bracketing all finite endpoints.
The long-delay construction is checked for sizes 2 through 32.
