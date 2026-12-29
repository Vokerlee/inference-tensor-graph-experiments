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
