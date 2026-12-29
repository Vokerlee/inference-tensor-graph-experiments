# Cross-architecture test of precision dispatch

[Predecessor and original controls](../reports/statistics/2026-12-28-layout-dispatch/README.md).
The question is whether one optional INT8 block is still useful when
the reference is already optimized and a runtime could commit to the
extra block without measuring activations.

## Decision fixed before collecting the new prices

Prediction. The effective cost of switching storage formats depends on
which operations reuse a tensor. Normalization or a projection may make
one layout consistently preferable. A greedy planner can then match an
optimal one even if the implementation includes transposes. Conversely,
if two requests prefer opposing exits at an earlier cut, a common
irrevocable decision is impossible. A price conflict confined to one
capture may just reflect timing noise.

Use MobileNetV2, ResMLP-12, ConvNeXt-Tiny and DeiT-Small. Use a binary
request for a whole block, with activation-dependent dynamic INT8 for
its controlled products or FP32 for all. Keep nonlinearities in floating
point. This restriction changes the previous alphabets. Compare two
independent timing passes on the same host without pooling prices.
Compute minimum peak delay over every binary word, a pair witness for
positive delay where feasible, and the maximum additive regret of local
selection. Freeze choices using the first pass only. Check the same
routes under the second pass.

## Isolating one additional decision

For a chain of n blocks, limit the reference to at most floor(n/4)
INT8 blocks and protect the final block. This common budget creates
room for a change and is not an accuracy guarantee. Select the least
profiled cost by dynamic programming over layout and count. INT8 here
still calculates activation scales at execution. Only the positions
are fixed. Also optimize the static schedule with one more slot.

Consider every additional position separately. Keep it only if the
two complete words admit a shared optimal prefix up to the test and
the extra INT8 block strictly reduces profiled cost. Select the largest
decrease, breaking ties by earliest block. Use the existing immediate
dispatcher for that menu. If none qualify, retain the reference and
report zero opportunities. Test both outcomes against the offline
optimum. This is the one-vote case with a deterministic continuation.
With a fixed reference the dispatcher can select a branch by one bit.
The cheaper branch is also available as an unconditional static plan.
An activation test earns its cost only through a useful quality tradeoff.

## Measurements and stopping rule

Measure at batch one with two CPU threads. Use the first ten Imagenette
training filenames per class for calibration and the blockwise 75th
order statistic of the peak-to-RMS ratio on FP32 inputs. Evaluate on
separate balanced validation images using the original 1,000 categories.
Hold out all evaluation images from schedule construction. This is a new
comparison on a known dataset, not an independent population sample.

Shuffle methods within images after warm-up. Include inference, probes,
conversions and selection. Separate setup, image preprocessing and
audit. Compare the FP32 optimum, fixed reference, best static with one
more slot, unconditional insertion, local and compiled conditional
execution, and a local rule accepting every approval before the last
block. Keep cost violations distinct from measured latency, report
paired timing and correct counts, and check if different routes change
votes. Static controls give the attainable saving without a new test.
A local path may incur excess even when both choices give the same mask.

Stop after the four architectures and a repeat on a fresh host if a
conclusion depends on price noise. Preserve failed transfers. Do not
change the thresholds, budgets or candidate set to rescue a loss.
Use python3 -B tests/test_layout_transfer.py for the small exhaustive
check of the fixed and optional plans.

## Additional precision menus

A second test asks if a richer set of requests requires more preview on
the very same prices. Adding options to a fixed request would change its
price. Here the old requests and every realization of them stay fixed.
Only the set of possible requests changes. Thus neither the worst required
delay nor worst greedy regret can decrease. A strict increase in both
captures would identify a persistent effect rather than a single timing
boundary. A zero result is informative. Run once on four backbones.

Add BF16 operands (precast weights, cast activation and return FP32 at
each managed product) and partial INT8. The partial action quantizes the
second pointwise product on both convolutional networks, the channel MLP
on ResMLP and the feed-forward sublayer on DeiT. Keep the attention score
and value products in floating point. A tensor dtype does not certify a
particular instruction set. Charge actual execution including conversions.

Use the same 100 calibration images and reserve validation filenames
51–80 per class for this study. Compare six programs in two shuffled
rounds per image. All retain FP32 as an available action and protect the
last block. Unrestricted allows every action regardless of the statistic.
The graded menu permits whole INT8 up to the 50th calibration value,
partial INT8 up to the 75th and BF16 up to the 90th. Removing BF16 gives
the partial menu. Binary admits only whole INT8 up to the 50th value.
Also test binary at the 75th value and FP32 alone. These thresholds
generate workloads and make no claim about accuracy.

Use the selected recoverable dispatcher from the first profile for all
programs. Among permitted entries select the one with least price if
all later requests are FP32. Resolve ties by request index with FP32
first. Skip the observation if all four ranges give the same action.
Every prefix must still attain the optimum for its FP32 completion.
The price of that completion never increases because FP32 was an option.
Compare actual predictions, timings and route prices, including repricing
the unchanged paths on the second capture. Do not select thresholds after
seeing evaluation labels.

## Cost of observing the current tensor

A fast mixed precision plan need not benefit from reading the activation.
The first graded study compares programs that can select different
products. To isolate observation, use a fresh price capture and ranks
81–90 of validation filenames in each class. Keep the four networks,
the calibration rule and the last-block restriction. Do not select
networks or thresholds from these timings.

Run five methods in three shuffled rounds at batch one. Compare all
1000 scores for equality before timing the three equivalent methods
and check their outputs again after each timed pass.

- Eager evaluates the statistic at every nonterminal block.
- Live omits it when every cell selects the same kernel and successor.
- Replay supplies the required cells from an untimed pass on that input.
  It keeps dynamic activation quantization and all selected operations.
  Its difference from live includes cell lookup and control overhead.
  This is a diagnostic with advance information.
- FP32 and the cheapest static mixture use no observation. Optimize both
  over all physical layouts. The static mixture can use any mode except
  at the final block. It ignores per-image permissions and supplies a
  lower bound on additive kernel price. Check its predictions separately.

Prediction. At equal kernel sequences the price advantage over replay
vanishes by construction. Eager can pay for many irrelevant tests if
one mode already dominates. Compare paired latency ratios and omitted
tests, retaining zero omissions, reversals and classification losses.
Stop after one complete host capture. These 100 images per network
measure execution overhead and do not establish accuracy equivalence.
