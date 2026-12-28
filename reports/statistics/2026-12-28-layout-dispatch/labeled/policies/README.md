# Use a compiled approval policy in the inference loop

[Price and safety criteria](../../recovery/prices.md) · [Initial labeled test](../README.md) · [Compilation](../../../../../scripts/layout_deploy.py) · [Replay](../../../../../scripts/layout_veto_check.py)

## Start with a concrete decision

From this repository or the extracted verification kit run

    python -B -S scripts/layout_deploy.py --threads 2 --scope full --mode mixed --votes 100001111000 --output policy.bin

The argument gives approvals in execution order. The program prints the
fixed and revised precision masks, local kernels and total profile price.
It creates a new file without overwriting an old table. Try a deployment
where keeping the existing schedule is provably sufficient.

    python -B -S scripts/layout_deploy.py --threads 2 --scope primary --mode mixed

The fixed and revised tables coincide. That result applies to this
baseline, approval contract, profile pair and exact price objective.

## Replace the supplied prices

1. Build one game per configuration using the [two-block representation](../../recovery/README.md#try-two-blocks).
   Supply one common bit encoding for the products, assign executable kernel
   IDs, and price the final conversion. Include all zero and approved masks.
2. With `PYTHONPATH=scripts`, import `compile_pair` and `bind` from
   `layout_deploy`. Call `plan, program, tables = compile_pair(games, allowed, incumbent)`.
   The incumbent is a legal mask tuple. Omit it to minimize the sum of
   profile prices across all binary approval streams. This is an offline
   operation. It can take exponential time. Use short chains first.
3. Choose profile j at launch and call `blob = bind(tables[j], program)`.
   Keep the profile fixed. The compact byte representation permits at most
   255 states, masks and kernel IDs from 0 to 254, and terminal state 255.
   An incompatible table or an unsupported size requires a different
   encoding or a different contract.

Each state occupies six bytes. The first three serve a veto and the
next three an approval. A minimal loop in the embedding application is

```python
state = 0
for block in blocks:
    slot = 6 * state
    if blob[slot + 3] and approve(block, x):
        slot += 3
    mask, kernel, state = blob[slot:slot + 3]
    x = execute(block, kernel, x)  # includes the required input conversion
assert state == 255
x = restore(x)
```

The example requires the caller to define the activation test, kernel
bindings and restoration. Only skip the test when both slots are identical.
An approval must authorize the selected subset. For a required mask
use a matching kernel or obtain preview, without overriding the request.

## What was measured

The first ten Imagenette2-320 training filenames per class supplied the
100 calibration images already used by the labeled test. All runs keep
its thresholds, committed profile tables and original classifier mapping.
They exclude image preprocessing, table compilation and offline checks.
Images are in a fixed shuffled order with six warm-up images. Timed live
methods are randomly permuted for each image. The one- and two-thread
runs reuse images. They are paired evidence, not independent samples.

- `work` uses filenames 11 through 110 per class and `repeat` repeats
  the experiment on the same images. Both maximize nominal INT8 work
  while retaining the approved reference products on identical votes.
  The greedy control maximizes immediate INT8 work on the common menu.
  The local control does so on its own table.
- `price` uses filenames 111 through 210 per class. It compares minimum
  summed-price fixed schedules with their viable replacements. The
  primary pair uses one and two threads. The full pool uses all 24
  capture tables. Execution selects the corresponding primary table
  even for a policy shared by all 24.
- For each live replacement the matched replay gives **both** methods
  its recorded approval bits. Each timed replay decodes the route and
  executes the network, without recalculating the activation statistic.
  A skipped test has a zero bit. At such a state the replacement and
  reference masks are both zero. The capture checks exact equality
  of replacement logits against the live run.

The two training subsets are reserved for these comparisons and distinct
from calibration and validation. They are balanced convenience samples.
No claim of generalization to the complete ImageNet distribution or to
new hardware follows. Each profile is a recorded price table. A table
from another host need not predict absolute time on the replay host.

## First application check

The same 1,000 additional images were used with both thread settings.
On two threads, the full mixed program reduced the median from 37.11 to
35.68 ms. Correct predictions changed from 767 to 777. The full block
program reduced the median from 39.28 to 34.07 ms and correct predictions
fell from 817 to 777. The smaller approval alphabet and the cheaper
fixed schedule change the tradeoff. These observed differences do not
establish an improvement in model accuracy.

## Evidence

    python -B -S scripts/layout_veto_check.py

Check 52 reconstructs programs, verifies file membership across cohorts
and class counts, prices each route offline, and compares measured cases.
Each live record contains the approval bitmap, predicted class, minimum
price and elapsed nanoseconds. Bit zero denotes block one. In paired
records the bitmap comes from the live replacement. The audit counts
discordant predictions, per-image time ratios and 25 consecutive groups
of 40 images. Warm-up, repetitions and controls remain separate.

Fresh capture uses the work and price workflows in the experiment
repository. It needs the external images and checkpoint. The archive
includes measurements and the standard-library verifier only.
