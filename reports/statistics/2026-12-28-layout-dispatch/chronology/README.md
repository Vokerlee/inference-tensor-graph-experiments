# Do guarantees survive later measurements?

[Compiled controller](../controllers/README.md) · [Capture and stream replay](../../../../scripts/layout_live.py) ·
[Offline comparison](../../../../scripts/layout_chronology.py) · [Audit](../../../../scripts/layout_chronology_check.py) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52223585120)

Use six consecutive captures on the same EPYC 7763 host for each
combination of model and thread count. Freeze a controller from the
first two and test on the last four. The preview is fixed in advance
at zero for MobileNetV2 and one or two future requests for ResMLP
with one or two threads. The other planners see all requests and
minimize the first, second or arithmetic-mean training table. They
break ties by the lexicographically smallest sequence of kernel IDs.
All policies use the same physical implementations. No later cost
enters policy selection.

## Results in ns

The first price column is the worst excess on the two training
profiles of this run. Remaining columns maximize over every word
and the four later captures. Every value is relative to that word's
own oracle on the corresponding profile.

| Model, threads | Training bound | Frozen table | First | Second | Mean |
|---|---:|---:|---:|---:|---:|
| MobileNetV2, 1 | 0 | 0 | 0 | 0 | 0 |
| MobileNetV2, 2 | 0 | 19,086 | 19,086 | 19,086 | 19,086 |
| ResMLP, 1 | 173,453 | 271,828 | 702,936 | 271,828 | 271,828 |
| ResMLP, 2 | 61,526 | 1,274,677 | 1,245,981 | 1,237,390 | 1,274,677 |

The two-profile guarantee failed to extend to later captures in three
of four configurations. The online table and full-preview mean have
equal maxima on this panel. There is no evidence here of a smaller
worst excess than offline mean pricing on future captures. Profile
changes are neither independent trials nor proof of a particular
cause of drift.

## Why the mean planner ties

In all four configurations, the frozen table emits exactly the same
kernel IDs as the offline mean planner on **every** word. There are
4,294,967,296 words per MobileNetV2 configuration and 68,719,476,736
per ResMLP configuration. The counts of distinct but equally good
routes and strictly worse mean-price choices are both zero. Equality
of decisions forces equality of realized costs under any later prices
on the same legal actions. This explains the ties without extrapolating
from the worst words or treating the later captures as replicates.

To count agreement, condition on the controller row, pending requests
and entering layout. For each fixed continuation, the relative price
of the two suffix layouts is enough to reconstruct both offline actions.
Group suffixes by that difference and two flags. One records whether
all controller actions attain the minimum. The other records whether
they also match the tie rule. Sum counts over all legal input symbols.
The comparison uses a different CPU and new training profiles from the
[earlier fixed-mixture counterexamples](../mixtures/README.md).

## Executing the decisions

For each configuration take a maximizing word on each of the two
design profiles and four tests. A generator reads masks, releases
kernel IDs as each deadline arrives, and supplies those choices to
the running network. Each word is replayed on ten other images,
including repeated words. All 240 streamed outputs were finite and
matched their materialized-route counterparts element for element.
This checks execution of the same routes. No classifier performance
or wall-clock advantage follows.

## Reproduction

Run from the experiment root with the Python standard library.

```sh
python3 -B scripts/layout_chronology_check.py reports/statistics/2026-12-28-layout-dispatch/chronology
```

The audit reconstructs the table and all maximum losses. For each
offline rule work backwards, grouping suffixes by the difference
between their two planned prices. For each pair of entering layouts,
retain the largest realized loss against any rival path. This
recursion is checked on 60 enumerated games. A separate count of
route agreement also tracks whether every action is optimal and
whether it wins the lexical tie. Check against direct enumeration
on 24 games. The audit checks the retained output digests structurally.
Full tensor equality was tested at capture time.

[MobileNetV2, one thread](mobile-1.json) · [two](mobile-2.json) ·
[ResMLP, one thread](axis-1.json) · [two](axis-2.json) ·
[Host](cpu.txt) · [Environment](environment.txt) ·
[Full workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/6e5f301122a1936aa97d657103d7a6db13e90b24/.github/workflows/layout-holdout.yml).
