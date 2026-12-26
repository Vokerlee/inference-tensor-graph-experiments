# Can an unsigned activation range change the required store after a skip?

## Frozen prediction before reading the selected weights

Test the last 64-channel residual block of the
[TAESD decoder](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/taesd.py#L14-L27).
Use its [decoder order](https://github.com/madebyollin/taesd/blob/fdbae2df989db95761f482efb8977e1182fb68d2/taesd.py#L49-L57),
the last of the three internal convolutions of that block, then
the identity skip addition and final ReLU. Read only the header
and corresponding FP32 or FP16 weight and bias ranges of
[taesd_decoder.safetensors](https://huggingface.co/madebyollin/taesd/tree/614f76814bbe30edbe2e627ace1c2234c81a2c0e).
The expected sequential indices are 18 and 4. Verify the structural
mapping including the final RGB projection at index 19. Stop on a
graph mismatch. No forward pass, selection of another layer or threshold fit.

The [SDXL trained-filter result](../../reports/statistics/2026-12-25-sdxl-window-frontier/README.md)
is development evidence. It motivated checking all corner ranks and
actual reachable readout intervals. Here both the model and receiver
change. The decoder source code and checkpoint revision were known
at selection. Do not treat arithmetic replication on these same
weights as another transfer test.

## Question and decision

For a 1024 by 1024 fragment with 64 channels, give the program
68 KiB of input-dependent state. This is 256 lines of 256 bytes for
two rows of four-bit digits and another 16 lines for scale metadata,
tails and work. No memory of a particular deployed chip is asserted.
Compare two **different numerical contracts** at the same store.
Both use four-bit activation fields. The unsigned mode reclaims the
sign bit on the nonnegative operand. The alternative explanation is
that the extra digit choices are immaterial after the skip and ReLU,
or that a better exact code fits both.

- Predict a one-visit raster implementation for ceiling seven.
- Predict **no** one-visit implementation for ceiling fifteen,
  even with input-dependent spatial order, arbitrary coding, partial
  computation and arbitrary delivery order. The target is the
  rounded block output, not the dot, scale or pre-ReLU value.
- Require an exact software control for ceiling fifteen when repeats
  are allowed. A two-stripe program using at most 2,048 repeated
  vector visits should fit. Charge repeated access explicitly.
  Also check the larger store sufficient without replay.

A visit gives one complete nonnegative BF16 activation vector at
the last convolution input. Sites vary independently. The skip is
an independent, nonnegative BF16 operand available by address.
It provides no advice about unvisited activations. The obstruction
must hold on a single skip tensor fixed for all activations, even
if it is known before execution. Require each output vector once
as a final write-only packet. No auxiliary state, re-reading output,
preparatory scan, regeneration or feedback in the one-visit case.
Include input-dependent control, work and stored results. Immutable
weights, code and constants are free. Count only visits to the
convolution operand in the repeat control.

## Numerical boundary

Use BF16 activations in [0, 8] and arbitrary nonnegative finite
BF16 skip values.
For each learned filter row use scale alpha = RN32(max |w| / 127)
and round the exact quotient w / alpha to a nearest integer,
clamped to [−127, 127]. Keep the checkpoint bias b exactly. All
rounding uses nearest with ties to even. For each zero-padded
3 by 3 window choose the least integer e in [−127, 127] covering
its peak with Q times 2^e, Q equal to 7 or 15. Use e = −127 at zero.
Round each activation divided by 2^e once to an integer. Form the
exact integer dot j. Deliver only

    BF16(max(0, RN32(RN32(b + alpha * 2^e * j) + skip))).

The inner operation rounds once. Treat overflow in the test as a
failure. These are proposed contracts for the fragment, not claims
about checkpoint execution, the reachable range of its trained
prefix, reconstruction quality or speed.

## Falsification criteria

For Q = 15 predict the following joint sufficient certificate.

1. All four 64 by 64 quantized corner matrices are nonsingular.
   Test modulo 65,537 and independently over the integers.
2. At steps 2^−5 through 2^−1, zero and (n ± 1/4) times 2^−5 for
   n from 1 through 14 give 29 distinct digit tuples. A later
   tap can force any step using a digit of 15. For each output,
   hole tap and step, reserve a lane of least absolute weight
   (first in case of ties) for that digit. Give the other lanes
   all digit choices 0 through 15. Take the longest consecutive
   integer interval [l,h] in the attainable sum, lowest in a tie.
3. For each channel choose a **single** nonnegative BF16 skip.
   It is the least BF16 value at least max(0, −A) + 4 alpha,
   where A is the smallest real value of
   b + alpha * 2^e * (z_min + h) across the 45 cases.
   Bound earlier contributions z by letting every other tap lane
   vary from zero to the largest early digit at that step,
   independently. This gives z_min and z_max by weight signs.
4. Predict different delivered endpoints at z+l and z+h for
   **every** integer z in [z_min, z_max], in all 2,880 cases.
   Verify by a sufficient rounding enclosure and/or direct
   monotonic endpoint checks with an independent arithmetic audit.
   One differing pair in a consecutive run excludes a constant
   plateau. Thus a change of an earlier integer sum can be
   exposed by some common offset. Check this reasoning together
   with the product input domain and atomic packet condition.
5. The directed window argument should force at least
   (2 × 1024 − 8) × 64 × log2(29) bits, above 68 KiB.
   For both controls store a site exponent and one extra dyadic
   rounding decision along with each nonnegative digit. Use four
   bits per lane for Q = 7 and five for Q = 15, including that
   decision. Audit the ring, the overlap, all output coordinates
   and the local working allocation.

Any failed required certificate must be reported. It would leave
the corresponding exclusion unsupported unless a legal fitting
program actually disproves it. Do not switch to a pre-addition
receiver, a different filter, a different range or an easier skip.
