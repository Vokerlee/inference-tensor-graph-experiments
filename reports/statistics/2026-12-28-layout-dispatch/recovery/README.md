# Optimal dispatch that can return to FP32

[Decision guide](../README.md) · [Independent menus](../immediate/README.md) · [Compiled tables](guard.json) · [Maximality and conflicts](recovery.json) · [Switching](branches.json)

At handoff, decide whether the application can store one cost table per
execution configuration. If so, select it before the first block. The
precision controller can then read each activation, request an allowed
mask and still return to FP32 for the entire remaining suffix. The
dispatcher minimizes the sum of profiled kernel and restoration prices
for the actual mask sequence. It cannot certify prediction quality.

[Deploy one policy on several configurations](#deploy-one-policy-on-several-configurations) · [Retain existing INT8 work](#retain-existing-int8-work)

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

## Deploy one policy on several configurations

[Price guarantees and minimum price control](prices.md) · [Executable schedules](cheapest.json)

Suppose a runtime chooses a thread count at startup but a common controller
must make the same precision options available on every installation. Match
the block order and bit meanings first. Measure each configuration separately.
Never switch the cost table inside one invocation.

1. For each profile call `greatest(game)` from `scripts/layout_portable.py`.
   It checks the number of words accepted by an exact dispatcher against the
   number supportable one at a time with the same FP32 escape requirement.
   Every word in the first set belongs to the second. Equal cardinalities
   certify that no other dispatcher can add a word. A failed check means
   that ties force a choice. Do not claim universality by intersecting
   arbitrary maximum-size solutions.
2. Run `rows = common(tables)` on the certified dispatchers. Start at
   `s = len(rows)-1`. A mask `m` is legal if `rows[s][m]` is not `None`.
   Advance to that index and issue the same mask on the selected local
   dispatcher. State 0 in the common menu marks completion. The local
   kernel table uses its own numbering and its own terminal sentinel.
3. Before adding a machine use `compare(rows, new_table)`. If any words
   are lost, inspect its shortest excluded prefix and recompile the
   intersection or keep a separate policy for that machine.

This construction is exact for fixed known profiles. A common word must
be individually supportable everywhere. Conversely its prefixes and their
zero completions belong to every local table. Restricting local choices
to the intersection therefore preserves both optimal price and recovery.
The common object describes precision. The kernel identifiers can differ.

With the first 16 profiles the intersection contains 10,006,023,078 words.
Adding the next two one-thread captures separately removes none. Each of
the next two two-thread captures rules out the prefix 0, 6. With all 24
captures, including both labeled runs, the common menu has 50 nonterminal
states and 5,593,184,698 words. The largest independent product with FP32
available everywhere has 1,792 words. This is a count of options, unrelated
to their frequency, prediction accuracy or throughput.

## Retain existing INT8 work

A controller may allow INT8 for the block or veto it. Suppose the existing
implementation uses a fixed mask per block when allowed, and zero otherwise.
Use this procedure if every existing INT8 product must remain available for
every identical veto sequence. Choose the permissible masks according to
the application. Whole blocks allow only 0 and 7. A partial mask is safe to
consider only if the caller explicitly permits any subset on approval.

From the repository root or extracted archive, in a shell with Python 3.12

```sh
PYTHONPATH=scripts python -B -S - <<'PY'
from layout_branches import profiles
from layout_portable import common, greatest, labeled
from layout_upgrade import compile_upgrade, fixed, simulate

base, extra = profiles()
games = {**base, **extra, **labeled()}
rows = common([greatest(g)[0] for g in games.values()])
allowed = range(8)
size, plan = fixed(rows, allowed)
_, policy = compile_upgrade(rows, plan, allowed)
votes = [1] * 12
issued = simulate(rows, policy, votes)
assert all((a & b) == a for a, b in zip(plan, issued, strict=True))
print(size, plan, issued)
PY
```

Here the reference maximizes total nominal INT8 work for an all-approved
stream subject to availability under all veto patterns. For an existing
legal schedule substitute its masks for `plan`. The update selects a
superset of the approved reference mask only if it can meet every remaining
commitment after both possible votes. The secondary objective sums nominal
INT8 work equally over veto streams. It does not model their frequency.

In the 24-profile mixed case the reference has 3,554 units on all approvals.
One unit is 4 × 196 × 384 multiply-accumulates. Across the 4,096 veto streams,
the update adds work on 3,216 streams and preserves the reference on the rest.
Choosing the largest immediate admissible work without a suffix check drops
at least one committed product on 928 streams. An activation-based veto can
itself change when earlier products change. The inclusion statement applies
only to identical votes. Remeasure latency and application quality.

The objective matters. In a separate single-profile minimax test with
whole-block permissions, a conditional policy never improved the worst
unnecessary FP32 block count over the best independent menus in 20 tables.
With separate product permissions, four tables improved in product count.
Minimax work and preserving an existing plan answer different questions.

```sh
d=reports/statistics/2026-12-28-layout-dispatch/recovery
python -B -S scripts/layout_service.py "$d/service.json"
python -B -S scripts/layout_portable.py "$d/portable.json"
python -B -S scripts/layout_upgrade.py "$d/upgrade.json"
```
