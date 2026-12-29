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

## When the activation changes later votes

Use the feedback table when each approval is computed from the current
tensor. The incumbent and replacement must start from the same input,
read the same votes while their executed prefixes agree and bind equal
masks to identical deterministic kernels. The first different mask can
change every later vote. Accept a change only if every possible new
continuation costs at most the cheapest continuation of the reference
through the last common vote, separately for every price profile.
An approval still has to retain the bits requested by the incumbent on
that **observed** approval. The counterfactual reference is used only
to bound the price. It need not process an image.

From the extracted archive or the repository root, use a fresh output path.

    python -B -S scripts/layout_feedback_table.py --votes 000001111111 --output guarded.bin
    python -B -S scripts/layout_feedback_table.py --mode mixed

The command prints the fixed schedule, the replacement for matched
votes and the feedback table. Each line of prices compares one issued
word with the reference at the point where their masks first differ.
A matched policy can exceed this stronger limit. The binary contains
only the feedback table. Reuse the six-byte state format above. For
another graph pass its profile list, allowed masks and optional fixed
mask tuple to `compile_feedback`. Bind the resulting program to the
table for the selected profile before the first block. The input must
satisfy the local greatest-language check used by `compile_pair`.

| Profiles | Masks | Matched changes | Feedback changes | Matched changes exposed to a higher price |
|---|---|---:|---:|---:|
| 24 | Whole blocks | 2,368 | 1,024 | 320 |
| 24 | Mixed | 2,176 | 0 | 1,336 |

All counts are out of 4,096 possible vote streams. The last column
counts the streams on which the **issued word** can cost more than
some reference continuation on at least one profile. Even other words
may become unavailable when the dispatcher has to commit before the
suffix is known. In particular, zero changes in the mixed case means
that a reader requiring this guarantee should keep the existing table.
The table comparison does not imply a bound on elapsed time or prediction
quality. Check 53 independently enumerates reference minima and bounds
the number of possible first changes using only the all-veto continuation.

[Results](../../recovery/reactive.json) · [Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52413542815)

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

## Full validation split with frozen prices

[Hosted capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52412812232) · [Frozen request code](../../../../../scripts/layout_deploy_validation.py) · [Input order](validation/heldout.json) · [Machine](validation/cpu.txt)

Run the complete validation workflow with `study=matched` to repeat
this comparison. The first 100 training examples, prices and thresholds
are unchanged. The validation images were used in an earlier study of
different controllers. They are separate from the training subsets above.
We kept all 3,925 images, the original 1,000 output classes and the
original order from the validation protocol. Check 52 now also prints
results by groups of 157 consecutive images and by whether the issued
masks changed. It compares all recorded prices against offline planning.

| Policy | Median live ms | Correct |
|---|---:|---:|
| FP32 | 35.96 | 3,207 |
| Whole block, fixed | 33.07 | 3,211 |
| Whole block, matched guarantee | 24.40 | 3,000 |
| Mixed, fixed | 30.03 | 3,011 |
| Mixed, matched guarantee | 27.52 | 3,014 |
| Mixed, fixed on two profiles | 20.37 | 2,858 |
| INT8 | 14.49 | 2,732 |

Here each invocation computes its own live approvals. The guarantee
covers only the additional replay with common votes. The median for
each method includes the activation tests actually performed. A ratio
of two such medians is different from the median of paired ratios.
The number correct alone cannot establish equal predictions. Inspect
both directions of disagreement before changing a production policy.

## Independent reference votes after the first changed mask

[Hosted capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52416057373) · [Programs](feedback/programs-2.json) · [Machine](feedback/cpu.txt)

Choose `study=feedback` in the same validation workflow. Each controller
reads its own tensor. This second capture uses the same order and voting
rule on a different EPYC host. Compare within each row group, without
dividing by a time from the preceding capture. Only the whole-block
contract has a nontrivial feedback policy in this study.

| Profiles | Policy | Median live ms | Correct of 3,925 |
|---:|---|---:|---:|
| 24 | Fixed | 39.07 | 3,210 |
| 24 | Matched | 33.95 | 3,008 |
| 24 | Feedback | 37.20 | 3,017 |
| 2 | Fixed | 34.77 | 3,137 |
| 2 | Matched | 32.43 | 2,882 |
| 2 | Feedback | 34.47 | 2,887 |

Check 52 compares the observed live reference price with the lower
envelope over every reference suffix. Even when the bound holds,
a change late in the network can alter many predictions. On the two
profiles, **only the final block** can change under this guard.
The net loss was 250 correct answers in that comparison alone.
Preserving a price does not certify the use of INT8 in that block.

## Keeping a block in FP32 after compilation

The last-block comparison above motivated this follow-up. We fixed
the site to protect **before** running the next comparison. The input
list comprises training filenames 211 through 710 in each class. They
are distinct from the earlier policy comparisons and calibration data.
This is a holdout for the choice of restriction. It is not a test of
generalization beyond the original ImageNet pretraining set.

[Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52419269271) · [Input order](protected/heldout.json) · [Local tables](protected/programs-2.json) · [CPU](protected/cpu.txt)

In the extracted archive set `PYTHONPATH=scripts` and use the following
calls. Positions start at one. Apply the same restriction on all target
profiles if a common precision program is required.

```python
from layout_feedback_table import compile_study
from layout_protect import protect

game, plan, tables = compile_study(threads=2, mode="block", scope="full")
guarded = protect(tables["feedback"], plan, [12])
```

The function copies veto responses to the approval slots. Because the
reference already requires FP32 at position 12, its issued masks and
reference price do not change under this edit. The proof does not cover
forcing zero at a block with nonzero incumbent commitments. An attempt
to protect block 1 of this schedule fails by design.

Run check 54 to verify all 4096 input streams and the measured pairs.
The benchmark uses two threads. The matched policy has a price bound
for shared approvals only. The feedback policy allows independent later
votes. The two-profile control removes 22 profiles from the contract.
Only compare elapsed times within this capture.

On the EPYC 9V45, the two protected policies
gave 183 and 190 more correct answers than their unprotected counterparts.
These are **net** differences. See check 54 for the discordant counts and
paired time ratios. Neither protected policy recovered the entire gap to
the 24-profile fixed schedule. A reader requiring the stronger price
guarantee should compare the fixed and feedback rows directly, then
test the quality margin on the intended inputs.

### Rebind the same policy for one thread

The [one-thread capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52421690069)
uses a separate EPYC 9V74 host. Select `protected-one` in the same
[workflow](../../../../../.github/workflows/layout-deploy-validation.yml).
The 5,000 image identities, their order and the package versions agree
with the two-thread capture. Check 54 rebuilds both local tables, reports
mask and prediction differences per input, and checks every price.
The files [cpu-1.txt](protected/cpu-1.txt) and
[environment-1.txt](protected/environment-1.txt) describe the second run.
Compare methods **within** a column. The hardware also changed, so the
difference between columns does not isolate thread scaling.

| Policy | One thread, median ms | Two threads, median ms | Correct in each capture |
|---|---:|---:|---:|
| FP32 | 66.24 | 30.41 | 4,083 |
| Fixed | 60.12 | 27.32 | 4,079 |
| Matched | 42.64 | 18.27 | 3,837 |
| Matched with last block protected | 45.11 | 18.90 | 4,020 |
| Feedback | 53.22 | 23.80 | 3,848 |
| Feedback with last block protected | 53.26 | 23.82 | 4,038 |
| Two-profile fixed control | 45.67 | 19.63 | 3,984 |
| INT8 | 23.59 | 7.94 | 3,402 |

For a different chain start with [the input format](../../../../../docs/layout-apply.md).

## Test the greedy rule before compiling a common policy

Check 55 runs [the greedy comparison](../../../../../docs/layout-apply.md#decide-whether-to-use-the-simple-rule)
on each of the 24 archived prices. With both sides forced to FP32 at
the last block, there are 2,048 possible mask words for either choice
of an approval mask. A separate enumeration checks the maximum gap in
each case. The counts below are profiles, not devices.

| Approved mask | Zero gap, same word | Zero gap, common approvals | Zero gap, independent future votes |
|---|---:|---:|---:|
| 7 | 16 | 16 | 0 |
| 6 | 17 | 17 | 0 |

For mask 7 the worst same-word excess was 246,984 ns, for mask 6 it
was 288,191 ns. These are table prices. Compare policies for a specific
deployment, since a profile on which the rule succeeds cannot certify
a different one. The independent-vote test admits a rival choosing any
permitted subset. Failure does not exclude a safe improvement over one
fixed reference.

## Start from prices on one machine

The [capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52425276274)
uses a new EPYC 9V45 host for all stages. The
[driver](../../../../../scripts/layout_onboard_images.py) collects
the first 10 training files per class for calibration and reserves
ranks 711 through 810 per class for assessment. It retains all 1,000
classifier outputs. Rankings refer to filenames sorted within class.
Check 56 verifies disjointness from the calibration, validation and
previously used training filenames. This concerns controller selection,
not model pretraining.

We measured all 27 block choices, both transposes and the final handoff.
One sample image provided inputs for 3 warm-ups and 21 timed calls per
choice. The one-thread and two-thread tables are shared by all methods
that use prices. We optimized a common fixed schedule over all binary
approval streams first. Before running any dynamic method, we enforced
the previously chosen veto at block 12 on all of them. The fixed method
uses the resulting schedule as is. Feedback can add INT8 only at
optional positions. The greedy methods take every approval at the
first 11 blocks and minimize only current price including the incoming
conversion and any terminal handoff. Mask 7 lowers all three products.
Mask 6 keeps token mixing in FP32. Neither uniform control uses votes.

| Policy | Median ms, one thread | Median ms, two threads | Correct in each capture |
|---|---:|---:|---:|
| FP32 | 54.69 | 29.07 | 828 |
| Fixed | 26.29 | 14.93 | 802 |
| Feedback | 26.30 | 14.97 | 802 |
| Greedy, mask 7 | 26.29 | 14.97 | 802 |
| Greedy, mask 6 | 26.95 | 15.06 | 801 |
| INT8 | 11.88 | 7.63 | 698 |

The fixed masks already request all permitted products on approval.
No extension is possible under the same restriction. The difference
from FP32 includes changes to arithmetic and a loss of 26 correct
answers. It cannot be credited to feedback optimization.

### What a new deployment pays

The recorded calibration took 5.555 s on preloaded tensors. Collecting
the two profiles took 26.641 s and 14.039 s, including correctness checks
of FP32 variants. Conversion to transition tables, compilation of common
menus, fixed selection and feedback synthesis took 1.06, 5.65, 0.29 and
79.49 ms respectively in this capture. The last stage buys no extra
INT8 opportunity here. A direct implementation of the greedy rule only
needs prices for its own permitted masks. This run measures full profile
collection and does not estimate a minimal profiling cost.

Check 56 reports the total measured difference over the same 1,000
inputs. For each thread count, it charges the entire common preparation
against FP32, or only additional feedback synthesis against fixed.
A positive uncharged difference D nanoseconds gives an illustrative
break-even count ceil(1000 times preparation / D) if the same mean
savings persist. This extrapolation is not an observed crossing. No
count is reported for a nonpositive difference or identical programs. The measurement excludes
downloads, decoding, model construction, output checks after inference
and warm-up of the six policies. Each timed image includes the controller
and classification. The [saved inputs](fresh/fresh.json) contain the
profile prices, approval thresholds, tables, identities and setup times.
Run [the capture workflow](../../../../../.github/workflows/layout-onboard.yml)
to measure again. New prices may produce a different policy.

Both fresh profiles gave **byte-identical fixed, feedback and greedy
mask-7 programs**. Their predictions and masks also agree per image.
Their small timing differences are repeat measurements of identical
code. Use the simple rule in this case. Exhaustive comparison found zero
same-word and matched excesses for both approval masks on both profiles.
This does not certify price dominance against all independently diverging
rivals.

With the full two-profile cost charged once, setup took 46.32 s. The
1,000 feedback executions saved 28.86 s at one thread and 14.22 s at
two threads relative to FP32. Neither repaid setup. The corresponding
same-mix estimates are 1,606 and 3,258 images if one uses just one of
the two configurations throughout. FP32 was uniquely correct 47 times
and the feedback policy 21 times. Apply the accuracy requirement before
considering these estimates. If measurements are already available,
exclude sunk profiling costs and compare the actual alternative tables.

### The cost of the first observation

A user with whole-block approvals can ask for one extra vote after the
last committed block. On this 24-profile reference the test is at block
7 and only follows an INT8 block 6. With a final veto, a single test
covers exactly the same opportunities to depart from the reference as
continued feedback. Later choices can have different consequences.

[Capture](../../../../../.github/workflows/layout-query-images.yml)
[52430211447](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52430211447)
uses the same 5,000 inputs and approvals for a follow-up diagnostic on
an EPYC 9V74 with two threads. The inputs are reused. Only the test
rule is shared, since different executions can see different activations.
The order of seven methods was shuffled for each image. The probe-only
control evaluates the statistic if eligible and discards its result.
Its logits were compared element by element with the fixed logits
during inference. The 73 isolated observations on calibration inputs
had a median cost of 32.288 microseconds.

The [records](protected/queries.jsonl.gz) store image name, target and,
for each method, effective votes, queried positions, top-1 prediction,
selected price, optimal price for the issued word and elapsed ns.
Bit zero refers to block 1. The [tables](protected/controls.json)
include the isolated observations. Run `python -B -S scripts/layout_query_check.py`
to recheck the programs, issued words, prices and paired summaries
without images or pretrained weights.

### Independent image list and hand-written rules

[Capture](../../../../../.github/workflows/layout-hand-images.yml) ·
[Run 52441624810](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52441624810) ·
[Programs](last/tables.json) · [Records](last/final.jsonl.gz)

Keep the model, 24 profiles and thresholds fixed. After the other
comparisons, take every Imagenette training filename with rank greater
than 810 in its class (1,369 images). The new list is distinct from
those used to choose the policies. It is not a new domain or a holdout
from model pretraining. On a two-thread Xeon 6975P-C, run the eight
methods in three separately shuffled orders on each image. Check votes,
predictions and prices across repeats before taking the per-method
median on that image. No method is selected on this set.

- `fixed` and `once` use the compiled paths. `continued` permits
  further changes but protects block 12.
- `simple` and `hand` use the same respective mask rules as `fixed`
  and `once`, choosing kernels by immediate price. `extra` also
  tests block 7 when block 6 received a veto.
- `greedy` tests every block except 12 and chooses local kernels.
  `fp32` uses the offline all-FP32 plan without activation tests.

Check 60 (`python -B -S scripts/layout_hand_check.py`) separates invalid
words, offline price changes and loss due to the physical path on each
of 24 profiles. The small manual rules have only three relevant bits.
Live measurements use one fixed price table. Each record lists name,
class, within-class rank and, for each policy, effective votes, test
sites, prediction, selected price, offline price and three times in ns.

### The price of preserving a prefix

[Threshold capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52445641333) ·
[Records](allowances/final.jsonl.gz) · [Programs](allowances/tables.json)

Use the `thresholds` option in the same workflow for this diagnostic
and `local` for the preceding hand-written controls. The inputs are
reused. The EPYC 9V74 host runs two threads. The field order is unchanged.
The names `once` and the integers denote respectively zero and positive
allowances above the new word optimum in profiled ns. Each makes at
most one change, keeps all earlier kernels and preserves the original
price on every profile. `continued` can change more than one block.

Run `python -B -S scripts/layout_prefix_loss_check.py` for the observed
cut conflict and the six distinct thresholds (check 61).
Run `python -B -S scripts/layout_switch_check.py` for every profile,
threshold and vote stream, followed by the live comparison (check 62).
The paired ratio on just the changed inputs is conditional. The sum
ratio charges all three timed executions on every input. An increased
number of permissible words need not yield a large time saving.
For your own data see [the compiler](../../../../../docs/layout-apply.md#price-a-change-when-earlier-layouts-are-fixed).

### Recheck the decisions after changing hosts

Check 62 also compares the two saved program sets on all 4,096 vote
streams, then matches images by filename, rank and class. For continued
switching it cross-tabulates equality of the physical path (mask and
kernel ID at every block) with equality of the top prediction. Both
hosts use the same calibration record, model digest, package versions
and continued-switching program. The kernel IDs specify the requested
operations, not the instructions chosen by a native library. A mismatch
does not identify the numerical cause. Keep output validation in the
deployment test even if every recorded dispatch choice agrees.

### Stability of the price comparison and repeated execution

[Check 63](../../../../../scripts/layout_margin_check.py) ·
[Capture workflow](../../../../../.github/workflows/layout-hand-images.yml) ·
[Repeat records](replication/final.jsonl.gz) · [Programs](replication/tables.json) ·
[CPU](replication/cpu.txt) · [Packages](replication/environment.txt)

Run `python -B -S scripts/layout_margin_check.py` from the repository
root or the extracted layout kit. Use both comparisons below when
deciding whether to deploy the one-change rule.

1. **Would changing recorded prices reverse the decision?** Hold both
   kernel paths fixed. The baseline uses votes 1 and 6. The extra test
   at 7 is needed only if vote 6 approves. Among eight triples, only
   the two where both 6 and 7 approve change the path. Audit both
   on all 24 profiles. Include the final conversion. Group by
   (block, incoming layout, mask, kernel), with a separate terminal
   entry for each final layout. Within each group subtract the fixed
   charge from the one-change charge. A common entry cancels. If the
   sum is −S and the absolute differences sum to D, a relative bound r
   permits worst excess −S + rD. Raise prices for positive differences
   and lower them for negative differences to attain the bound. Equal
   costs are allowed. No charge difference means the order is stable.
   The smallest safe radius across changed paths is 556995/10149417
   (about 5.488%). At 10%, two comparisons on one profile can reverse.
   Under a single multiplier shared by all entries of each block, the
   minimum becomes 713662/814632 (about 87.605%). This tests frozen
   paths. It cannot certify continued optimality, the cost of the
   activation test, prediction agreement or elapsed time.
2. **Does the observed timing recur?** Repeat the local comparison on
   the same 1,369 images. The [new capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52532334953)
   ran the `local` series at [9f18f025](https://github.com/Vokerlee/tensor-inference-experiments/tree/9f18f025ecc3491ff9877c4445492e18af1d2dbd).
   Use the workflow with that revision, model digest and two threads.
   Torch seed 173 and shuffle seed 52314 reproduce the original
   protocol. The new job uses the original program bytes and order
   schedule. It does not supply independent images. Take each policy's
   median over three times per image, divide fixed by candidate,
   then take the median across images. Check 63 also reports separate
   round ratios, counts above one, and changed predictions relative
   to the initial run of the same policy. The allowances capture
   compares different controls but uses equivalent active rules.

| Capture | Host | One change | Continued |
| --- | --- | ---: | ---: |
| Initial local comparison | Xeon 6975P-C | 1.0232 | 1.0495 |
| Allowances | EPYC 9V74 | 1.0524 | 1.1129 |
| Repeated local comparison | EPYC 7763 | 1.0234 | 1.0522 |

The repeat gave 1,106 correct predictions for fixed, 1,107 for one
change and 1,084 under continuation. Hand-written local choices gave
1.0229 with 1,107 correct, greedy gave 1.2190 with 1,088 correct and
FP32 gave 0.9566 with 1,109 correct. The compiled single-change rule
preserves the modeled price comparison. These times do not establish
a speed advantage over the hand-written single-change rule.
