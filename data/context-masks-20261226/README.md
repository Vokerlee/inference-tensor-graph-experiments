# Which responses can share an additive correction after saturation?

[Previous bias and clipping control](../../reports/statistics/2026-12-26-context-service/README.md)

## Frozen service prediction

This is a deduction test on previously used W8 coefficients. No
claim of an independent network or a new training distribution.
The new condition concerns relations across the two output panels.
Use the same per-row integer expansion W of shape 256 by 64 at
the original output order. Test whether concatenating its two
128 by 64 panels horizontally gives rank 128 modulo 65537.
If the test fails, record the failure and do not permute the
rows or change the modulus to rescue this prediction.

Keep the following 64 activation masks in the listed order.
Index coordinates by 0 to 63. Use the parity of the bitwise
intersection of the coordinate with j, for j from 1 through 63.
Append the complement of the first mask. Expect 32 ones per
mask and minimum pair distance 32. Each pattern is used 32
times at each site. A masked-off activation is zero, a live
one lies in [8,255]. The signed common shift in each channel
may independently take any integer in [-8,-1]. It is supplied
by a separate input after local preparation. This is a declared
conditional block with explicit structured gating. These patterns
are not attributed to the GCResNet checkpoint.

Use exact byte saturation before W and require the first integer
accumulators. Repeat the previous skip and second projection as a
numerical check on deterministic inputs. Predict bit agreement
with one correction per mask per output panel. Include a control
applying one common projected shift everywhere.

## What would change the design?

With 2048 positions per site and 128 output lanes require a
comparison against arbitrary prediction and late reassignment.
For two different panel and mask pairs the response difference
should have rank at least 32. If confirmed, there exists a
common shift such that a shared additive bias cannot cover two
different pairs even with 2^33 preselected candidate vectors
per packet. The counting argument must also cover the cost of
retargeting, separate adds and falling back to ordinary matrix
issues. Compare against free retargeting as well.

Use a 128-tick matrix latency, one vector acceptance per tick,
one tick of vector delay and the two-product graph. Predict that
an addressable correction table reaches the same issue horizon
4225 as the unclipped program, at the cost of 128 bias products
and 2048 retained first packets. Predict that a single resident
bias with three exclusive ticks per new value after the first
cannot meet that horizon, even with free first corrections.
Check an ordinary program with free bias changes before judging
whether new hardware is needed. Retain the cost of preparing
the inputs and the dependency on pre-reply service.
