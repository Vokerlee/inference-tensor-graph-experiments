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
