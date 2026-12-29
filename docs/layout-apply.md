# Dispatch a chain with your own kernel prices

Use this example when a runtime decides at each block whether to allow
lower precision. Python 3.12 and the standard library suffice. From the
root of the extracted layout archive or checkout, run

```sh
python -B -S scripts/layout_apply.py docs/layout-prices.json --profile demo --votes 10 --output guarded.bin
```

The example has two blocks. With approval then veto, the existing
schedule (masks 0, 1 on approval) spends 3 + 4 = 7 units. On **the same
votes**, lowering precision at block 1 spends 2 + 4 = 6. The change can
also alter block 2's input. If the original run receives approval there,
it would spend 3 + 1 = 4. A price of 6 cannot beat 4. The feedback policy
therefore keeps the original decisions. Try changing the price 3 in the
first record to 5 and the price 2 in the next record to 0. Now even the
worst new continuation costs 4 against a reference floor of 6, so the
first replacement is safe in this model.

## Substitute a runtime

1. Choose a short, sequential region where two tensor layouts capture
   the information needed at the next block. Include conversions in
   each transition and the final handoff in `terminal` exactly once.
   Measure all candidates in the same integer unit, for example
   nanoseconds. Do not mix measurements across configurations.
2. Copy [layout-prices.json](layout-prices.json). For each named launch
   profile supply `initial` (0 or 1), `terminal` (a price per layout)
   and `layers` in execution order. Each row of a layer is
   `[entry layout, mask, exit layout, kernel ID, price]`. Give at least
   one row for every entry and mask. The kernel ID (0 to 254) must be
   unique within a block, entry and mask. Among equal-price kernels for
   one exit the lower ID wins. Only combine interchangeable kernels
   whose outputs preserve the assumed decision history.
3. Set `masks` to 2, 4 or 8. Each bit selects reduced precision at one
   site. Mask 0 means full precision. All profiles must agree on mask
   meaning, block count and the optional list of `allowed` masks. It
   must include 0. Set `incumbent` to the masks the existing schedule
   uses on approval. Omit it to minimize summed prices over all profiles
   and all binary streams, equally weighted. This search can be expensive.
4. Choose a profile once per invocation. Pass one test bit per block
   to `--votes` (1 approves, 0 vetoes). The bits only test the result.
   They are not available to the compiler when choosing the policy.
   `fixed` gives the reference, `matched` assumes common votes throughout,
   and `feedback` permits different votes after the first changed mask.
   The JSON includes the first change (one-based), prices and the lowest
   reference price consistent with the shared votes through that change.
   A matched policy can exceed this floor. Use feedback for live votes
   when earlier precision choices can alter later decisions.
5. The binary file defaults to feedback. Start at state 0. For a live bit
   `b`, read three unsigned bytes at offset `6 * state + 3 * b`.
   They are the mask, local kernel ID and next state. Run the identified
   kernel for the current layout. State 255 ends the chain. Retain the
   original kernel registry and execute the terminal handoff. The file
   contains no kernels or measurements. Use a fresh output name per
   profile. To suppress an optional site, repeat `--protect N` for blocks
   whose incumbent mask is zero. This edits the table without repricing.

The compiler rejects a profile without a greatest recoverable language,
an infeasible incumbent or a table requiring wider state indices.
A rejection does not establish that no other dispatch strategy exists.
The price comparison requires identical votes up to and including the
first different mask. It does not bound task accuracy or wall time.
Validate predictions and elapsed time with live inputs before deployment.

## Decide whether to use the simple rule

For a single mask on approval and zero on veto, run

    python -B -S scripts/layout_greedy.py docs/layout-prices.json --mask 1

This command tests **always accept** with the cheapest current transition.
A final conversion is charged at the last block. Supply `--protect N` to
require FP32 for both sides at a known position. Here that is a restriction
on the comparison itself. The command ignores any stored incumbent.

Read the three worst excesses, in the same units as the prices. Zero
means that even the strongest rival in the indicated class cannot find
a cheaper path. A positive gap includes both mask and kernel sequences
that realize it.

* **word** compares paths executing the same masks. Zero suffices when
  the requests are binding.
* **matched** also lets the rival decline approvals. Zero certifies
  the simple rule against any subset of the same approvals.
* **feedback** additionally lets the votes diverge after the first
  different mask. Zero is sufficient even with that freedom. A positive
  gap can require a divergence that never occurs in a given network.

In the two-block example the gaps are 0, 0 and 2. At the first approval
the simple policy spends 2 and the rival can spend 3. After divergence,
the simple policy may see a veto and pay 4 at the second block while
the rival sees approval and pays 1. The totals 6 and 4 explain the gap.
Protecting the second block sets all three gaps to zero.

The comparison assumes that both executions give identical votes up to
and including the first mask change. It permits an offline rival. A
failure demonstrates the limit of this guarantee, without proving that
a different causal controller will always do better. Test every required
profile. If a guarantee fails, try the fixed-schedule compiler above.
If all required tests pass, greedy dispatch already suffices for the
price criterion. It still needs an independent quality test.

## Charge for observing the activation

A fixed FP32 block can skip its activation test. An adaptive alternative
may have to pay for that test even when the answer is no. In a tail
where the fixed schedule has no remaining INT8 commitments, the compiler
below can limit those extra tests per input.

Provide an explicit incumbent. Keep its decisions through the last
nonzero entry. In the remaining blocks allow zero or a single nonzero
mask on approval. The following example changes the reference in a
copy of the two-block file so that both positions are optional.

    python -c 'import json; d=json.load(open("docs/layout-prices.json")); d["incumbent"]=[0,0]; json.dump(d,open("tail.json","x"))'
    python -B -S scripts/layout_tail.py tail.json --profile demo --mask 1 --budget 1 --votes 01 --output once.bin

After each reference prefix, the compiler tries each optional position
in isolation and requires a recoverable path at no price increase on
every profile. The table tests eligible positions in order until the
first approval or exhaustion of the budget. It takes at most one optional
INT8 opportunity. Read the approval only when the two slots in a state
differ. A bound on the number of tests would be meaningless if the
runtime computed them unconditionally.

With budget 1 the example tests the first position and receives a veto
on 01. With budget 2 it can then use INT8 at the second position. The
three budgets 0, 1 and 2 allow changes on 0, 2 and 3 of the four possible
streams respectively. `offers` counts distinct issued prefixes by their
number of eligible positions. `changed` counts full binary streams, which
need not be equally probable during inference.

If each additional test costs at most c time units, the price including
those tests exceeds the fixed price by at most budget times c. Under a
constant positive fee the all-veto continuation attains this bound when
enough positions are eligible. This is a bound for one additive cost
model. Measure elapsed time and task quality independently. Use the
unrestricted feedback compiler when taking further opportunities after
the first approval matters more than bounding the number of tests.

### Allow an insertion before a later commitment

```sh
python -B -S scripts/layout_tail.py docs/layout-prices.json --anywhere --profile demo --mask 1 --budget 1 --votes 10 --output insertion.bin
```

With `--anywhere`, the policy can also test optional positions before or
between fixed commitments. On a committed block the mask on approval is
fixed and a veto requires zero. On an optional block there is just one
possible addition. After the first change the program returns to the
incumbent **rule**, consulting the approvals from its new activations.
The original masks need not repeat.

The demo as supplied gives no safe change. After the two price edits
at the top of this guide, block 1 becomes eligible. The program can then
change on both streams beginning with 1. The suffix-only compiler cannot
change either one because the last commitment is at block 2.

On each profile the compiler compares the maximum cost of returning
to the rule after an insertion with the minimum cost of leaving it
unchanged. Missing transitions reject an insertion. Both sides include
the final restoration. The `offers` histogram now counts the eligible
sites conditional on each stream of mandatory votes. The profile states
needed to test eligibility are combined at compilation. The serialized
policy still needs six bytes per reachable state. Prefer the smaller
suffix-only variant when earlier optional positions never help.

Check 59 compares with unrestricted policy search on short chains and
enumerates continuations of all feasible fixed whole-block plans in the
two measured profile groups. This guarantee does not cover changing a
mandatory mask to a larger one when a later approval arrives.

### Price a change when earlier layouts are fixed

```sh
python -B -S scripts/layout_prefix_loss.py docs/layout-switch.json --mask 1
```

For each prefix through the last committed block, keep the incumbent
kernels up to the insertion. For each optional position in the final
FP32 segment compute the least cost of switching there and returning
to FP32. The output shows two differences, maximized separately over
the supplied profiles, in the same integer units as the input.

- `excess` is the minimum allowance needed above the offline optimum for
  the changed word. Use zero if every issued word must be optimal.
- `increase` compares the same path with leaving the schedule unchanged.
  Require a nonpositive value to protect the old price.

The [two-block input](layout-switch.json) has an all-FP32 price of 6.
At block 2 the best informed route would cost 1 using layout 1. The
committed layout is 0. Switching still reduces the price to 4, with
excess 3 and increase −2. An insertion at block 1 instead has zero
excess but increases the price by 8. The two conditions are independent.

Select positions meeting both requirements. On the first approval at
a selected position, execute the listed `kernels` for the active profile
from that block to the end. Use the fixed program until then. Applying
two such suffixes to the same input is outside this calculation.

To compile the first admissible change under a given allowance, run

```sh
python -B -S scripts/layout_switch_table.py docs/layout-switch.json --profile demo --mask 1 --allowance 3 --votes 01 --output relaxed.bin
```

The example issues masks 0 and 1. With allowance 2 it issues two zeros.
The output table keeps the same six-byte interface. The activation test
fees are outside both price inequalities. This mode stops requesting
changes after the first accepted insertion. For the real deployment
comparison see [the repeated runs](../reports/statistics/2026-12-28-layout-dispatch/labeled/policies/README.md).
