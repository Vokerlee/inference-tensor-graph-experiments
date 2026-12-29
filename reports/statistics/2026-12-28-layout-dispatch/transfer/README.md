# Cross-architecture validation of kernel dispatch

[Dispatch results](../README.md) · [Study designs and controls](../../../../docs/layout-transfer.md) · [Machine-readable results](summary.json)

**Question.** Does a larger repertoire of arithmetic modes require more
knowledge of future requests? Can an implementation avoid reading the
activation without changing its decisions? The earlier
[1,369-image comparison](../labeled/policies/README.md) held a ResMLP
rule fixed. Here the four classifiers share the selection procedure,
calibration filenames and test splits. Prices, supported products and
admission thresholds are model-specific.

## How to use the result

1. If arithmetic is binding, profile each exit, compute the worst excess
   for the preview you can provide and compare it with your cost tolerance.
   No preview can be sufficient even for four requested modes.
2. If arithmetic is optional, protect required FP32 operations. Only
   expose choices with an optimal FP32 completion. If all allowed outcomes
   return the same kernel and state, skip the statistic.
3. Check all resulting predictions and measure full execution. If all
   modes are acceptable independently of the input, price an unrestricted
   static plan before paying for observations.

## Inputs and comparison boundaries

| Directory | Within-class validation ranks | Images per network | Rounds | CPU | Run |
| --- | --- | ---: | ---: | --- | --- |
| [binary](binary) | 1–50 | 500 | 3 | EPYC 7763 | [52604206180](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52604206180) |
| [bands](bands) | 51–80 | 300 | 2 | EPYC 9V74 | [52605679691](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52605679691) |
| [control](control) | 81–90 | 100 | 3 | Xeon 6975P-C | [52608059732](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52608059732) |

Batch one, two CPU threads, PyTorch 2.11.0, FBGEMM. Each rank is
one-based in filename order in Imagenette2-320. Score all 1,000 output
classes using the stored ImageNet index. Each calibration uses the first
ten training files per class. These validation subsets overlap the earlier
ResMLP diagnosis that informed last-block protection. They are separate
execution comparisons on the same dataset. Do not pool networks, hosts,
images and repeated rounds into independent replications.

Each study shuffles the methods per image and round. A paired ratio divides
the median reference time by the median method time **within an image**,
then takes the median over images. Times cover observation, physical
conversions, dynamic activation quantization and the forward call.
Calibration, weight packing, preprocessing and scoring are outside the
timer. Kernel prices use three warmups and 21 samples on one calibration
input per physical block choice and incoming layout. The first capture
sets the program. A second capture, when present, reprices the same paths.
Changing those prices can change the best decisions.

## One additional binary decision on 500 images

Optimize a static schedule using at most floor(n/4) whole INT8 blocks.
Keep the last block FP32. Find the cheapest single insertion that admits a
common optimal past for acceptance and veto. Compare with local selection
under the same rule, taking the insertion unconditionally, reoptimizing
the static schedule with one more slot, and accepting each activation
approval with local kernel choice. The test uses the 75th smallest
peak/RMS ratio. Speeds are paired against the original mixed schedule.

| Network | Extra position | Switches | Local | Compiled | Extra static slot | Aggressive | Local/compiled violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | none | 0 | 0.999 | 0.998 | 1.000 | 0.763 | 0/0 |
| ConvNeXt-Tiny | 12 | 365 | 1.015 | 1.014 | 1.019 | 1.080 | 135/0 |
| ResMLP-12 | 5 | 379 | 1.025 | 1.025 | 1.030 | 1.174 | 0/0 |
| DeiT-Small | 10 | 417 | 1.026 | 1.027 | 1.031 | 1.253 | 0/0 |

Violations count images priced above the fixed reference on the capture
used to plan. Repricing the same paths retained these counts. Local and
compiled choices produced the same requests and top predictions on every
image. Compiling removed the 135 ConvNeXt violations without a median
latency advantage. Unconditional insertion attained the price of the
optimized extra slot on all four networks, including the no-change case.
The resulting controls can execute identical kernels and their small
timing differences do not establish an effect.

| Network | FP32 | Fixed | Extra slot | Compiled | Aggressive | Changed labels, aggressive vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | 383 | 378 | 378 | 378 | 378 | 12 |
| ConvNeXt-Tiny | 424 | 424 | 424 | 424 | 423 | 1 |
| ResMLP-12 | 392 | 393 | 392 | 393 | 386 | 52 |
| DeiT-Small | 435 | 434 | 432 | 433 | 428 | 21 |

Correct counts out of 500 are descriptive. A budget of INT8 blocks
cannot be used as an accuracy bound. For example, on MobileNetV2
the aggressive rule changed 12 labels without changing the total correct.

**Binding binary plans differ from the optional test.** On ConvNeXt A
and B the two minimum worst-case delays were 2 and 4. In B, 8,192
of 262,144 possible words require the full four-request preview. The
word using INT8 at blocks 10 and 16 and the one using it at 10 and
15 agree through block 14. They require opposite exits at block 11.
The smallest penalty forced by that pair is 15,099 ns at delay 3.
The full minimax excess with 0, 1, 2, 3 and 4 requests is 243,998,
99,116, 15,099, 15,099 and 0 ns. The final zero follows from the
exact dispatcher. These are counts of possible words and profiled
costs, not an empirical request distribution or measured latency.

## Can adding modes change the penalty without changing preview?

At unchanged prices extend the binding FP32 and INT8 request set with
partial INT8, BF16, or both. The forced requests cover all blocks here,
including the last. Every previous conflicting pair is still possible.
The minimum worst-case preview cannot decrease. It stayed unchanged
for all eight profile comparisons. However the best achievable worst
additive excess at zero preview did increase (microseconds below).

| Capture | Binary | +Partial | +BF16 | Both | Both with one future request | Exact preview |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXt A | 38.266 | 50.975 | 49.553 | 52.688 | 1.774 | 2 |
| ResMLP B | 15.272 | 15.272 | 119.096 | 119.096 | 0 | 1 |
| Other six | 0 | 0 | 0 | 0 | 0 | 0 |

For ConvNeXt A, all FP32 and BF16 only at block 17 disagree on the
optimal layout after block 15. Their prices through layouts 0 and 1
are in [the first capture](bands/convnext.json), under
`profiles[0].menus.all.certificates.conflicts[1]`. The unavoidable
penalty on this pair is 1,774 ns. It equals the minimax excess with
one request of preview over all words. On capture B the conflict
disappears. For ResMLP the order of appearance reverses. Neither
nonzero requirement persisted in both captures of this study.
The binary comparison on EPYC 7763 used separate prices.

## Optional arithmetic on 300 images

The last block stays FP32 from here on. At each earlier block, use
the peak absolute activation divided by RMS. Thresholds refer to
ordered values among 100 calibration images. Binary permits all
controlled products to use INT8 below or at the 50th value. Binary75
uses the 75th. Partial adds partial INT8 through the 75th value to
Binary. Graded adds BF16 through the 90th value to Partial. Open
allows all modes, retaining the same FP32-completion selection rule.
It is distinct from the fully optimized static control below.

| Network | Binary | Binary75 | Partial | Graded | Open | Correct FP32 → graded | Top-1 changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | 0.960 | 0.985 | 0.966 | 0.966 | 1.072 | 216 → 218 | 6 |
| ConvNeXt-Tiny | 1.213 | 1.511 | 1.350 | 1.541 | 1.976 | 261 → 261 | 0 |
| ResMLP-12 | 1.377 | 1.694 | 1.757 | 1.875 | 2.251 | 240 → 235 | 30 |
| DeiT-Small | 1.343 | 1.854 | 1.581 | 1.720 | 2.108 | 253 → 254 | 4 |

Speedups here are relative to FP32 including the effect of different
arithmetic. Graded selected BF16 on 791, 1,982, 440 and 1,330 blocks
in table order. Only ResMLP chose partial INT8 under Graded. It gained
nine and lost fourteen correct classifications. No graded path exceeded
the FP32 price in capture A. Repricing those same paths on B gave one
exception in MobileNetV2. Its graded latency exceeded FP32 in the median
even though the profiled price was bounded.

## Can feedback reverse a BF16 saving?

This follow-up uses the archived 300-image runs, without new timings,
changed thresholds or refitted tables. Compare Partial (FP32 and two
levels of INT8 coverage) with Graded (the same choices plus BF16).
At each block a band is one of four intervals of peak divided by RMS.
The new mode may alter band membership at later blocks.

The [paired-table check](../../../../scripts/layout_band_comparison.py)
computes Graded minus Partial in profiled nanoseconds, including final
layout restoration and excluding observation. Propagate the smallest
and largest accumulated differences per pair of table states and
incoming layouts. Both policies receive the same band until the first
kernel difference. Then compare two assumptions.

- **Shared** keeps the bands identical throughout, including all possible
  completions of any observations that Partial skipped.
- **Split** allows separate bands after the first different kernel. It
  bounds possible losses but may include sequences no actual input produces.

For each fixed state pair, the next state and cost increment depend only
on the selected bands. Retaining just the extrema is exact for these two
models. A direct three-block enumeration checks both, including restricted
bands. The verifier checks each timed path against the corresponding
observations and both bounds. It also checks that the first different
kernel uses BF16 and that common probes agree through that decision.

| Primary prices | Largest shared increase (ns) | Live increases | Of those, slower in elapsed time | Largest live increase (ns) |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 | 0 | 2 | 2 | 35,672 |
| ConvNeXt-Tiny | 0 | 0 | 0 | 0 |
| ResMLP-12 | 0 | 0 | 0 | 0 |
| DeiT-Small | 0 | 21 | 20 | 5,508,325 |

On the primary prices every increase required a different later band.
Both traces recorded a disagreement in every such case. For DeiT,
even though exact layout decisions required no preview, a shared-band
comparison missed all 21 reversals. Neither test compares the two
policies with the all-FP32 price. Both stayed within that separate bound.

For the largest DeiT increase, image `n02102040_1782.JPEG`, Partial
chose partial INT8 at block 1 and Graded chose BF16. At block 2 the
ratios 21.8215 and 21.7238 straddled 21.8021. Partial again chose partial
INT8, Graded chose full INT8. Replaying all original bands would save
4,198,946 ns. The live route instead cost 5,508,325 ns more.
These are sums of block prices, not measured inference latencies.

[Detailed bounds](bands/replay.json) list the two price captures in order.
Repricing the **same paths** on the second capture keeps the 21 DeiT
reversals but gives 25 on MobileNetV2. Of those, 23 already have a
strict increase for all completions of the Partial observations.
Price changes can invalidate shared-band dominance. These two captures
are not independent samples of inputs. Run check 64 or the audit below.

## Cost of a statistic at identical arithmetic

On a fresh capture compare testing every nonfinal block with testing
only states whose choice could change. Replay supplies the relevant
cells from an untimed pass and still runs the same dynamic kernels.
The three variants must match exactly on all scores using torch.equal
and select the same path. Static jointly minimizes over modes and layouts
without activation permissions, retaining final FP32.

| Network | Live/eager tests | Eager time / live | Live time / replay | FP32 time / live | FP32 time / static |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | 400/1,500 | 1.152 | 1.040 | 0.958 | 0.987 |
| ConvNeXt-Tiny | 1,700/1,700 | 0.999 | 1.120 | 1.379 | 1.625 |
| ResMLP-12 | 1,100/1,100 | 0.999 | 1.060 | 1.600 | 1.732 |
| DeiT-Small | 1,100/1,100 | 1.001 | 1.042 | 1.732 | 1.821 |

MobileNetV2 saved 1,100 tests. Live beat eager on all 100 images
with paired quartiles 1.147 and 1.159. On the other backbones the
same test removed no observations. Unrestricted static was faster
in the median than live on every network. The three top-1 totals
for static, live and FP32 coincided per network, but the live run
changed one MobileNetV2 prediction. These comparisons do not support
a claim that adaptive execution beats unrestricted static execution.
Revisit the tradeoff for other measured prices, target distributions
or externally mandated per-input precision limits.

## Sensitivity to repeat choice

This is a post hoc check of the same captured calls. No additional runs
or fitted thresholds enter it. [Results by network and control](repeats.json)
are generated by [the repeat audit](../../../../scripts/layout_repeat_check.py).
With Python 3.12 run `python3 -B -S scripts/layout_repeat_check.py` from
the repository root. An optional path can point to the transfer directory
of the original verification archive (revision e5c825be). The script checks
all twelve reported median ratios before analyzing their stability.

Take one recorded time per method and image independently. The least
possible median ratio pairs the fastest reference with the slowest
alternative on every image. Reversing the choices gives the upper
endpoint. Both follow from monotonicity of the median and are attained.
These are bounds over saved repeats, not confidence intervals. The paper
uses ratios of within-image medians. A ratio above one favors the alternative.

| Adding BF16 to Partial | Reported ratio | Selection range | Both rounds faster | Relative order changed | Range of class medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 | 1.002 | 0.979–1.024 | 79/300 | 1.001 | 0.992–1.008 |
| ConvNeXt-Tiny | 1.114 | 1.103–1.128 | 296/300 | 1.114 | 1.080–1.147 |
| ResMLP-12 | 1.065 | 1.055–1.078 | 239/300 | 1.071 | 1.048–1.107 |
| DeiT-Small | 1.042 | 1.028–1.065 | 206/300 | 1.042 | 1.013–1.102 |

The order column restricts the ratio to 134 images where the two methods
swapped their relative position across rounds. Each class contributes 30
images to its own median in the final column. The MobileNetV2 effect
changes sign across rounds and classes. On ConvNeXt 292 of 300 inputs
have the slowest Graded time below the fastest Partial time.

For compiled versus local selection every network's interval contains
one. For live versus eager observation only MobileNetV2 has a strictly
positive speed advantage across all choices, with bounds 1.134–1.175.
The same input and host are reused. Independent hardware, fresh prices
and additional images could give different results.

## Reproduce

Run `python3 -B -S scripts/layout_transfer_check.py` from the repository
root with Python 3.12. This reads the archived inputs with the standard
library. It checks paths against raw kernel choices, all reachable
activation cells against all alternative layouts for the same prefix,
the FP32 recovery bound at each cut, seeded order, timing ratios,
prediction counts and the saved summary. The recorded classes and
times are evidence inputs. A replay cannot recreate the score vectors
or validate a stopwatch.

To repeat live, use the CPU workflows for
[binary](../../../../.github/workflows/layout-transfer-images.yml)
and [graded](../../../../.github/workflows/layout-bands.yml) with
`mode=full`, and the [observation control](../../../../.github/workflows/layout-observation-control.yml).
Their commands pin the checkpoint revisions, Python versions and CPU
packages. The captured source revisions are
[be09db43](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/be09db43583f6ee109f129f62d3703218fc9e5e8),
[cb140081](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/cb1400813e34ed587640bea8f0c54eaaee006ab8)
and [e75feed4](https://github.com/Vokerlee/inference-tensor-graph-experiments/commit/e75feed48a6db25704bd641960cda3699d5dbff5).
The two PR merge refs recorded in revision.txt have the same trees as
their respective published commits. Each directory includes CPU
metadata, environment, checkpoint digests, calibration observations,
model price tables and gzip JSON lines of individual executions.

The first two directories store filename, class and ordered rounds.
Each method records ns, predicted class, kernel IDs, optional probes
(graded only) and both route prices. The control file stores filename,
class, live route, eager cells, predictions and ordered timing rounds.
Mode IDs are 0 FP32, 1 full INT8, 2 partial INT8 and 3 BF16.
Full refers to controlled linear operations within each block.
The observations used to grant permission are separate from computing
activation quantization parameters inside FBGEMM.
