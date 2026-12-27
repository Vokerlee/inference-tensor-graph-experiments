# Cold deadline at the final residual code

Use the [identified affine map](../../reports/statistics/2026-12-27-tied-receiver/README.md)
and [paired machine](../../reports/statistics/2026-12-27-paired-spatial/README.md).
The scope is independent 4 × 4 patches and fixed prequantized
weights and inputs. Count time from cold transformed weight
and bias load through every final 8-bit clipped answer. Keep
the residual path tied to the same patch. Use 64 groups of
256 tiles. The 64 MiB source must hold all initial and final
objects. Both argument and result stores remain limited to
2 MiB each.

Reserve one initial tick for bias. In the previous calendar
before this global shift, tile i begins at 1024+8i. Store
its four center vectors in a separate single-access memory
at offsets 2,3,4,5. Read at 5422+8i through 5425+8i.
Use four short staging registers and consume 64 lanes per
tick from 5425+8i, then two ticks of vector latency. Predict
550 slots suffice and 549 overwrite a live vector. Check
a port conflict with reads postponed until the first drain.
Audit actual center coordinates, bias, operand lifetime,
rounding, saturation, skew, cold and final service.

Predict 136500 ticks including cold start. A conventional
one-direction linear program using at most two activation
forms per input channel and no mixing of output channels
needs at least 8.5 issues per independent tile even with
cross-tile coding. Check that the modeled finish first beats
this lower bound at 43 full groups. Invalidate the result
on any port, capacity or lifetime violation. A shorter
batch with no certified separation is not a measured loss.
The graph is a constructed block, not a dense frame or
a complete image model. No further filter data are needed.
