# How accurately must kernel times be known?

[Dispatch](../README.md) · [Frozen controllers](../controllers/README.md) ·
[Fixed weights](../mixtures/README.md) · [Verification run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52240983298)

## The decision

A ResMLP dispatcher knows two calibration tables A and B but cannot
observe which applies. Fix the acceptable excess time $T$ at the
**nominal** optimum of the best full-preview fixed-weight planner.
These are the existing 462,326 and 264,714 ns for one and two threads.
We ask how much the calibration prices can change before the compiled
dispatcher can no longer guarantee a strictly smaller worst excess.
We keep $T$ fixed. The crossing does not establish a reversal against
a newly optimized competitor.

One table applies throughout. Multiply charges by arbitrary factors
in $[1-r,1+r]$, $0\le r\le 1$. The last conversion has its own factor.
At **entry** granularity each of the 27 kernel and two transpose
prices per block has a factor. At **block** granularity one factor
applies to all 29 prices together. Both paths face the same prices,
including when they use an identical kernel from different layouts.

| Threads | Future requests | Nominal worst (ns) | First entry change | First block change |
|---:|---:|---:|---:|---:|
| 1 | 0 | 362,522 | 0.66688% | 23.25122% |
| 1 | 1 | 358,833 | 0.70090% | **24.97006%** |
| 2 | 0 | 323,207 | Already over | Already over |
| 2 | 1 | 221,528 | 0.21841% | 14.47263% |
| 2 | 2 | 214,036 | 0.32044% | 18.39844% |

Percentages round the common bound on all relative changes. The
first crossing may use many prices simultaneously. These are exact
worst-case calculations on supplied prices. They do not estimate
how often or by how much prices fluctuate in deployment. See the
[chronological test](../chronology/README.md) for out-of-sample results.

## Exact radius of a frozen dispatcher

Fix a word, a nominal profile and a rival path. For each independent
group of charges let $d_g$ be the dispatcher's payment less the rival's
payment. The worst excess against this rival is

$$
D+rS,\qquad D=\sum_g d_g,\qquad S=\sum_g|d_g|.
$$

Choose the upper endpoint for positive differences and the lower
endpoint for negative ones. Shared charges cancel before taking the
absolute value. The offline optimum at perturbed prices is handled
by maximizing over all rivals. Thus for nominal excess below $T$ the
first crossing is the minimum $(T-D)/S$ over positive slopes, if
this ratio is at most one. Merging charge groups cannot make it earlier.

[The verifier](../../../../scripts/layout_drift.py) reconstructs each
compiled table and checks its digest. At a given fraction it finds
the longest path over the dispatcher row, pending requests and two
layouts, using integer weights cleared of denominators. Start at one.
If the maximum is below target there is no crossing. Otherwise go
to the crossing of a maximizing line. Until equality this moves
strictly left through finitely many fractions. The [certificate](drift.json)
includes a word, an alternative route and a line for each positive
crossing. Reconstruct the corresponding perturbed table and reoptimize
that word from scratch to check equality.

## What if the dispatcher is redesigned?

At one thread and one request of preview, block scaling first hits $T$
on `000110600004` at $r=53591/214621$. Profile B supplies a difference
$355144+429242r$ ns. It reaches 462,326 ns even though its intercept
is below the nominal worst case.

[The full-preview check](../../../../scripts/layout_ceiling.py) fixes
this word and tries every physical route up to dominance. Keep four
coordinates per partial route, its largest perturbed excess against
a rival ending at either layout under each profile. Unreachable
coordinates start at minus infinity. Each extension maximizes over
the rival's preceding layout and kernel. Among routes ending at the
same layout a coordinatewise larger vector can be discarded because
all future updates are monotone and available to both. After the last
conversion minimize the largest coordinate. The minimum on this word
equals $T$. Since the one-step dispatcher stays below $T$ for **all**
words at every smaller radius, no deterministic policy without price
feedback can increase this radius even with all requests in advance.

On the other seven positive threshold words a better physical route
exists at the corresponding radius. The [routes and exact values](ceiling.json)
only bound those individual words. They do not certify a better
global dispatcher.

## Reproduce

From the repository root with Python 3.12 and no third-party packages

```sh
d=reports/statistics/2026-12-28-layout-dispatch/drift
python -B -S scripts/layout_drift.py "$d/drift.json"
python -B -S scripts/layout_ceiling.py "$d/drift.json" "$d/ceiling.json"
```
