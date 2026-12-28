# Kernel dispatch without knowing the active cost profile

[Budget derivation](../hidden/README.md) · [Best fixed mixtures](../mixtures/README.md) ·
[All tight words and routes](controllers.json) · [Compiler and verifier](../../../../scripts/layout_controllers.py) ·
[Runtime](../../../../scripts/layout_table.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52221618678)

A dispatcher sees requests but observes neither prices nor timings.
It must choose a single physical implementation per block. The price
profile is fixed for the complete sequence. How much state does it
take to attain the calculated two-profile guarantees?

| Model | Threads | Future masks | Worst excess (ns) | Compiled bytes | Largest stage (rows) |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 1 | 0 | 4,127 | 337 | 2 |
| MobileNetV2 | 2 | 0 | 3,054 | 265 | 1 |
| ResMLP | 1 | 0 | 362,522 | 441 | 2 |
| ResMLP | 1 | 1 | 358,833 | 2,831 | 17 |
| ResMLP | 2 | 0 | 323,207 | 1,449 | 13 |
| ResMLP | 2 | 1 | 221,528 | 7,394 | 51 |
| ResMLP | 2 | 2 | 214,036 | 51,420 | 393 |

The last row of each model and thread group attains the best possible
guarantee even with all requests visible. On two-thread ResMLP, the
last 7,492 ns of worst-case improvement costs one additional request
and 44,026 additional bytes in this representation. Sizes include
the header, stage offsets, starting rows and transitions. They exclude
code, kernel descriptors and compiler scratch space. There is no claim
of minimum storage, a bound on elapsed runtime or a population estimate.

## Why this also covers a continuum of prices

Fix a word and a deterministic controller independent of the actual
prices. Against any particular rival, its cost difference is linear
in the complete vector of prices. Taking the maximum over rival paths
gives regret. Thus the worst regret over any convex hull of complete
profiles occurs at a supplied vertex. Taking the maximum over words
preserves the result. Every controller has the same guarantee on the
vertices as on their convex hull, so the optimal value and least
preview for that value coincide as well.

This explains the difference from optimizing one weighted sum.
A single mixture is a possible price table. A controller minimizing
that table need not have the smallest worst regret over the whole hull.
The same mixture coefficient must apply to every edge and terminal
cost within a word. For example, take two blocks with a single layout,
an available zero-cost action and a chosen action costing (1,0) in
the first block and (0,1) in the second. Every fixed mixture gives
regret one. Independent endpoint choices at each block can give two.
The guarantee does not cover such drift.

## Run the dispatcher

From the experiment root, Python 3.12 standard library only.

```sh
python3 -B scripts/layout_controllers.py
cmp dispatch/controllers.json reports/statistics/2026-12-28-layout-dispatch/controllers/controllers.json
printf '0 5 0 2 7 7 7 6 7 1 2 7\n' | python3 -B scripts/layout_table.py dispatch/axis-2-h2.bin
```

The example is one of the two words ruling out fixed weights.
The first two lines are empty. Each subsequent request releases
a kernel. The last request also drains the last two queued decisions.
An ID indexes the lexicographic triples of
[block implementations](../../../../scripts/layout_lookahead.py).
For ResMLP the three option values represent two floating orientations
and dynamic INT8. For MobileNetV2 see the
[expand, depthwise and project options](../../../../scripts/pbqp_kernel_plan.py).
Call `Dispatcher.reset()` between sequences.

## Compilation and independent check

1. Tighten any offered pair of budgets to a feasible minimal pair.
   At a decision choose one kernel and one attainable child pair
   satisfying both bounds after the edge increments. Tightening loses
   unused slack without invalidating the guarantee.
2. Within each stage, share identical rows of (kernel, next row)
   pairs. Backwards induction gives the same outputs on every suffix.
   A row index fits in two bytes for these profiles. Kernel IDs use
   one byte. Two different feasible policies can require different
   numbers of rows.
3. Read back the serialized controller. For each profile take a product
   of its row, pending letters, current layout and a competing layout.
   Retain the largest accumulated cost difference for each state.
   Extend every input letter and every competing kernel, including
   the final conversion. This maximizes regret over all 2^32 or 2^36
   words and all legal rivals without using any budget frontiers.
   Replay each maximizing word via the streaming API and compare with
   ordinary offline path pricing.

The verifier uses the same legal transition tables as the compiler.
It checks the strategy and serialization given those tables. It does
not independently measure kernel costs. The workflow recompiles the
tables from [both captures](../../2026-12-28-layout-lookahead/replay)
and compares the complete record including binary digests.
[Host and Python version](environment.txt).
