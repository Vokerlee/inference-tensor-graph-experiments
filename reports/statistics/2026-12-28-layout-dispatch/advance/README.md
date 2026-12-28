# Which precision flags must arrive before their own block?

[Original profiles](../../2026-12-28-layout-lookahead/replay) ·
[Later profiles](../chronology/README.md) · [All deadlines and witness pairs](advance.json) ·
[Verification](verify.txt) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52226731169)

## A controller with one early flag

For the one-thread ResMLP profile B the only flag needed early is the
token-mixing precision of block 5. Publish it at block 4. Every other
flag can wait until its own block. The two words 000110000000 and
000100000000 differ on just this flag. They require opposite optimal
layouts after block 4, so delaying it further fails. The verifier
checks the sufficiency of this one-flag policy on all 2^36 words.

## Try the two paths

From the experiment root the [release dispatcher](../../../../scripts/layout_release.py)
accepts a reader callback. Before each block it requests just the new
flags, in the order shown by the first line of the protocol. Each
pair identifies a one-based block and a zero-based bit. A supplied
value is retained until its block uses it. For ResMLP bits 0, 1, 2
govern token mixing, channel expansion and projection. An asserted
bit selects INT8.

```sh
python3 -B scripts/layout_release.py axis-1-1 --word 000110000000
python3 -B scripts/layout_release.py axis-1-1 --word 000100000000
python3 -B scripts/layout_release_test.py
```

With `--word` only the input provider reads the complete string.
Without this option supply one line of binary digits for each
nonempty request. Orders and durations refer to the profile.
This command selects implementations without running the network.

[Physical replay](execution/README.md) matched the full-word route and
output on 460 paired executions over the eight original profiles.

The [audit](../../../../scripts/layout_release_test.py) propagates the
maximum excess over a rival path through the product of two layouts
and the known pending bits. It prices every possible reply on all
32 known tables. It also checks that removing the indispensable
early flag fails exactly at block 4.

## What is minimized

The precision controller supplies independent bits. All mask words
are legal and a flag becomes permanent when published. Its deadline
is fixed across inputs. The **lead** for a flag at block j published
at block i is j − i. Sum over flags. Equivalently, sum the counts of
early flags resident just before each decision, excluding the current
block. A uniform h-block preview releases every flag h blocks early
or at the first block. The table compares with the smallest feasible
uniform preview. No change to kernels, precision or costs is permitted.

| ResMLP prices | Uniform h | Uniform lead | Minimum lead | Early flags | Peak resident |
|---|---:|---:|---:|---:|---:|
| One thread A | 0 | 0 | 0 | 0 | 0 |
| One thread B | 1 | 33 | 1 | 1 | 1 |
| Two threads A | 3 | 90 | 54 | 31 | 9 |
| Two threads B | 3 | 90 | 42 | 31 | 8 |
| Common deadlines on these four | 3 | 90 | 64 | 33 | 9 |
| Common deadlines on all sixteen | 3 | 90 | 74 | 33 | 9 |

The additional twelve ResMLP profiles were collected for the chronological
study. Each is treated here as a **known** table. With two threads the
minimum leads in time order were 35, 41, 38, 27, 31 and 40, against
uniform leads of 63, 90, 90, 63, 63 and 90. No MobileNetV2 capture
requires early flags. Common deadlines allow a different dispatcher for
each known profile. They are computed retrospectively on the indicated
set and do not guarantee behavior for another table.

The reduced sum does not imply a proportional reduction in buffer size,
traffic or elapsed time. The peak for profile 2 A stays at nine bits.
The earliest required request can still be three blocks away. If the
controller produces indivisible masks or needs an unavailable activation
to decide a flag, this interface may not be usable.

## From conflicts to a calendar

At each cut compare words with the same prefix that force opposite
exits. At least one differing flag must be available by that cut.
Conversely, meeting every such requirement precludes any unresolved
opposition. Among completions of the revealed flags, the binary-layout
intersection argument in the [dispatcher study](../README.md) still
applies because successive revelations only remove completions.

Work backwards over two suffixes. A state records the pair of their
relative layout prices. Keep inclusion-minimal sets of differing future
flags, each with a realizing pair of suffixes. Prepending the same pair
of letters to any two realizations of one state adds the same differences
and transforms prices identically. Thus removing a superset is safe.
Join reachable prefix prices and retain strict opposite preferences.
Branch on one differing flag in an unmet requirement and advance its
deadline. The search can be exponential. It prices every way to separate
the retained pairs.

On all measured profiles every published early flag has a matching
single-flag witness. Consequently these deadlines are individually
necessary. With ties this need not hold. If 00 forces exit 0, 11 forces
exit 1 and both intermediate words allow either exit, either one of
the two flags suffices, but neither is individually necessary.

## Reproduction

The [verifier](../../../../scripts/layout_advance_check.py) reprices the
two forced exits, then propagates suffix intervals grouped by visible
bits to exclude unreported conflicts. Finally it checks 120 direct games
by enumerating complete paths and testing observation policies. One
requires a witness differing on multiple flags. Run with Python 3.12
and assertions enabled from the experiment root.

```sh
python3 -B scripts/layout_advance_check.py reports/statistics/2026-12-28-layout-dispatch/advance/advance.json
python3 -B scripts/layout_advance.py
python3 -B scripts/layout_advance_check.py advance.json
```

[Constructor](../../../../scripts/layout_advance.py) · [Workflow](../../../../.github/workflows/layout-advance.yml)
