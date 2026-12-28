# Optimal dispatch that can return to FP32

[Decision guide](../README.md) · [Independent menus](../immediate/README.md) · [Compiled tables](guard.json) · [Maximality and conflicts](recovery.json) · [Switching](branches.json)

At handoff, decide whether the application can store one cost table per
execution configuration. If so, select it before the first block. The
precision controller can then read each activation, request an allowed
mask and still return to FP32 for the entire remaining suffix. The
dispatcher minimizes the sum of profiled kernel and restoration prices
for the actual mask sequence. It cannot certify prediction quality.

## Try two blocks

From the repository root or the unpacked verification archive run

```python
from scripts.layout_guard import compile_guard

# Each triple gives price, exit layout and executable identifier.
first = [[(0, 0, 0), (1, 1, 1)], [(1, 1, 2)]]
last = [[[(0, 0, 3)], [(4, 0, 4)]], [[(3, 0, 5)], [(0, 0, 6)]]]
table, words = compile_guard(([[first, first], last], (0, 0), 0))
assert words == 3
for m in table.menu(0):
    kernel, state = table.issue(0, m)
    print(m, kernel, table.menu(state))
```

With request 0 the first kernel must exit in layout 0 to preserve the
optimal cost of 00. Request 1 in the second block would then cost 4, while
a dispatcher informed in advance pays 1 for 01. The menu exposes only
0 after 0 and exposes both choices after 1. Independent menus that allow
00 can keep at most two words. Concatenating copies at the reset layout
gives three choices per copy versus two. These prices are illustrative.

## Using measurements

1. Profile each allowed implementation at fixed tensor shape, batch size,
   thread setting and precision. Include conversions in the action and
   the final restoration in the terminal price. Use integer price units.
2. Arrange the triples as `layers[block][entry_layout][mask]`. Each list
   must be nonempty. Use mask 0 for the fallback. Replace each identifier
   with an index into your actual kernel registry.
3. Compile once with [layout_guard.py](../../../../scripts/layout_guard.py).
   Start each inference in state 0. Query the menu before taking the
   controller decision. Use mask 0 on a veto if that is the application
   policy. Execute the returned kernel and retain its next state.
4. If every request is binding, an unavailable mask means that the
   guarantee cannot be used on this path. Use preview or a preannounced
   plan where possible. Measure actual end-to-end time and task quality
   independently. A later FP32 operation cannot reverse earlier rounding.

## What the counts establish

For two layouts, let U be the minimum cost of the observed prefix ending
in either layout and R the minimum cost to finish on zeros. Keep a kernel
from the actual layout p only if U[p] plus its cost and the remaining R
attains the global minimum for the extended prefix followed by zeros.
The test is necessary because that completion must remain possible. It
preserves a shortest prefix and at least one zero continuation, so it
also suffices by induction. At ties, maximize the continuation count over
exits for each mask, then add counts over masks. Replacing the maximum by
a sum bounds the union of all possible supports, since it can double-count
words. Equality with this bound certifies a greatest support by inclusion.

On all 20 fixed ResMLP profiles, the summed path bound equals the compiled
support, between 30,686,661,440 and 68,719,476,736 words. All include the
uniform FP32 and INT8 plans. The packed tables use 192–656 bytes for two
one-byte fields per slot, excluding kernels, prices, weights and compiler
storage. Five independent-menu designs cannot admit both uniform plans.
On axis-2-0 the largest product allowing zero everywhere admits 150,000,000
words. The 608-byte table admits 43,957,391,658. Seven profiles already
accept all words with independent menus. Counts measure choice, not
request frequencies, speed or accuracy.

Under arbitrary profile switches the controller in [branches.json](branches.json)
shares one language across price histories. Its dispatcher learns the current
profile at each block. Without mandatory recovery, the maximum size is
13,395,928,112 for each of the two pools considered separately. Even an
all-zero request can force conflicting first layouts, as the two price
sequences in [recovery.json](recovery.json) show. The fixed-profile
guarantee must therefore be withdrawn if the price model changes mid-run.

## Verification

Run the following checks, numbered 41–43 in the layout archive.
The second compares forward and backward synthesis and small exhaustive
instances. The last challenges each packed policy against every competing
layout path and verifies the independent-menu comparisons.

    d=reports/statistics/2026-12-28-layout-dispatch/recovery
    python -B -S scripts/layout_branches.py "$d/branches.json"
    python -B -S scripts/layout_recovery.py "$d/recovery.json"
    python -B -S scripts/layout_guard_test.py "$d/guard.json"

## Allowing a bounded excess

[Records](union.json) · [Threshold calculation](../../../../scripts/layout_union.py)

Specifying a positive tolerance has a subtle consequence. For profile
axis-2-0 every plan belongs to some recoverable controller at 54,696 ns
of extra profiled cost. No single controller covers them all until
183,677 ns. A test of one plan at a time would certify the wrong
interface in this interval. At zero excess this profile has a greatest
recoverable language. Increasing the allowance to 54,696 ns makes
that property disappear. At 183,677 ns the full language works.

To check one word, propagate two vectors of prefix costs. The unrestricted
vector prices the cheapest path to each layout. The second keeps only
paths that can still finish with zeros inside the allowance after each
observed prefix. Once a path fails, a later discount cannot undo the
earlier commitment. If some path survives at the end, follow it until the
first deviation from this word and then accept only zeros. This policy
demonstrates individual feasibility. Conversely any policy serving that
word must provide all these zero continuations.

To test all words individually, retain the componentwise maximal vectors
of surviving costs for each normalized unrestricted vector. Future
extensions can only be harder from these vectors. A failed prefix gives
a counterexample. Binary search finds the least integer allowance.
The shared controller instead chooses its exit before the next request.
Its threshold is the zero-preview minimax cost. Ten two-thread profiles
show a strict gap, while all ten one-thread profiles have equal thresholds.
This is a property of the supplied tables. Different machines and capture
conditions preclude attributing it to the thread count alone.

Check 44 uses exhaustive path and policy comparisons on 120 short chains.
It also counts the union at zero excess without the dominance shortcut.

    python -B -S scripts/layout_union.py "$d/union.json"
