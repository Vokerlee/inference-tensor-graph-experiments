# Can a weighted average replace a two-profile dispatcher?

[Hidden prices](../hidden/README.md) · [Results and witness words](mixtures.json) ·
[Solver](../../../../scripts/layout_mixture.py) · [Independent check](../../../../scripts/layout_weight_check.py) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52220244176)

## Decision

For each model and thread count, choose a single weight w in [0,1].
Give the scalar planner **all requests in advance**. For a route of
prices A and B it minimizes wA+(1−w)B. When several routes tie, allow
the best one for each complete word, even if this choice requires an
extra optimization. Compare the worst excess over either profile's
own offline optimum. All prices below are ns from the same paired
captures. They measure cost in a planning model.

| Model, threads | Shared choice | Equal weights | Best fixed weight | One attaining w | Two-profile optimum | Least preview for this optimum |
|---|---|---:|---:|---|---:|---:|
| MobileNetV2, 1 | Layout | 0 | 0 | 1/2 | 0 | 0 |
| MobileNetV2, 2 | Layout | 0 | 0 | 1/2 | 0 | 0 |
| MobileNetV2, 1 | Kernel | 5,582 | 4,127 | 3113/5131 | 4,127 | 0 |
| MobileNetV2, 2 | Kernel | 3,054 | 3,054 | 1/2 | 3,054 | 0 |
| ResMLP, 1 | Layout | 208,798 | 208,798 | 1/2 | 208,798 | 1 |
| ResMLP, 1 | Kernel | 462,326 | 462,326 | 1/2 | 358,833 | 1 |
| ResMLP, 2 | Layout | 95,117 | 59,217 | 9053/21213 | 55,705 | 8 |
| ResMLP, 2 | Kernel | 342,194 | 264,714 | 125231/245527 | 214,036 | 2 |

The shared-layout control allows different implementations for the
same transition. Shared-kernel selection fixes one actual implementation.
On ResMLP with one thread even the immediate two-profile policy
(362,522 ns) beats every fixed mixture with full information about
requests. With two threads even a single future request (221,528 ns)
suffices to beat every fixed mixture. On MobileNetV2, tuning the
weight closes the gap. These results concern worst regret, not
typical operation, measured inference time or speedup.

## Why one or two words can exclude every weight

For one fixed word let (x,y) be a complete route's two excess costs.
Subtracting the two separate offline minima does not change any
weighted minimizer. Each pair is optimal on a closed interval of
weights, possibly empty or a single point. If w increases, the first
cost of a supported efficient pair can only decrease and the second
can only increase. Indeed, compare the optimality inequalities at
the two weights. After deleting dominated pairs, admissible points
with x and y both at most a given budget form a consecutive portion
of this ordered boundary. Their weight intervals join without gaps.

Thus a word permits one closed interval of weights at a fixed budget,
or none. Infeasibility over the whole language is witnessed by one
empty interval or the two words imposing incompatible extreme
endpoints. The claim relies on two prices, positive or zero weights,
and favorable tie handling. It imposes a single weight across words.

- **One word.** For one-thread ResMLP kernels the masks
  `0 0 0 0 0 0 6 0 0 0 0 4` admit regret 358,833 ns. No supported
  route on that word attains less than 462,326 ns. Even choosing a
  mixture after seeing this request sequence cannot close the gap.
- **Two words.** For two-thread kernels ask for at most 264,713 ns.
  Mask sequence `0 5 0 2 7 7 7 6 7 1 2 7` requires w at least
  125231/245527. Sequence `1 6 7 2 0 2 0 6 2 0 0 0` requires w at most
  9053/21213. These intervals are disjoint. Since prices are integral,
  the lower bound is 264,714 ns. Choosing a different weight for every
  word is outside this second comparison.

## Certifying attainable prices

For a fixed rational weight, keep all nondominated tied paths by
ending layout. Keep the two separate offline prefix minima per layout
as well. Subtract a common price pair from the tied paths and the two
respective minima from the offline arrays. Each shift contributes
an additive pair to the eventual regret. When normalized states agree,
every continuation gives the same set of remaining excess pairs.
Retain only coordinatewise maximal accumulated offsets for the adversary.
At termination include layout conversion, minimize the worse profile
loss over tied paths, then maximize over states and offsets. A separate
implementation prices lexicographic tie rules.

Use the maximizing words to constrain the next weight. This search has
a cap. The results are exact because lower certificates meet feasible
upper bounds in **every** row. The listed weight need not be unique.
The two-thread entries use favorable ties. A bare shortest-path solver
breaking ties arbitrarily need not achieve those guarantees.

## Reproduction

Run from the experiment root with the Python standard library.

```sh
python3 -B scripts/layout_weight_check.py
python3 -B scripts/layout_mixture.py
```

The first command regenerates the ResMLP lower certificates by a backward
route computation directly from raw profiles, evaluates exact rational
intersections and checks open intervals. The second regenerates
`mixtures.json` in the working directory. On 80 short games, full
enumeration checks the thresholds, the favorable optimizer and 1,636
comparisons with lexicographic tie rules.
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/22c8dbbbc4397838c38ed09746a92b7f55efaa31/.github/workflows/layout-mixture.yml) ·
[Environment](environment.txt).
