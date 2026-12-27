# A falsifiable memory step on the BF16 grid

Fixed before the first run on 27 December 2026 UTC. This changes
the [earlier register check](../../reports/statistics/2026-12-27-ordered-join/README.md)
by limiting what the late correction can know. It uses no checkpoints.

## Question

For a BF16 scalar of magnitude at most 127 take the eight nearest-even
digits f(t) = round(x / 2^t), t from 0 to 7. A packet has 112 independent
ready channels with linearly independent weights. Five native products
mix by one fixed scalar matrix with eight rows. The remaining information
can be encoded jointly, with arbitrary decoding into fixed integer
correction positions. Each reply also needs 208 new lanes in a 256-lane
issue. Neither masks nor mixing coefficients may depend on hidden values.

Predict at least 21 states per channel at 48 correction lanes, in the
sense of a joint lower bound of 21^112. A code using 42 lanes should
attain it. With 56 lanes predict that 15 states suffice. With separated
output coordinates and independent output scaling predict a 15-state
program at 42 lanes. Earlier read counts alone would miss this change.

## Independent search for a smaller code

Enumerate both signs of every BF16 word in range, including signed
zeros. Do not fill missing quarter steps with real-valued inputs.
Form bits y(i) = f(i) minus all coarser digits. For any rank-three
projection P killing the early decoder, the record must determine
P f. The columns multiplying the bits will be denoted by v(i).

- Normalize any independent triple among v(0) through v(6) to the
  coordinate axes. Such a triple is necessary since some channel has
  no correction at position 7 and all three projected unit vectors
  must be reproduced. Try every position of the triple.
- The full signed lower cube is present. If its projected image
  has fewer than 21 points, translating an eight-point positive
  basis cube by an extra column must overlap the existing 15 points.
  Thus each column comes from a finite difference set. Extend and
  test partial images directly. Do not assume a pattern of marks.
- Use the actual upper BF16 profiles for the final column. Predict
  at least six distinct offsets even before translating. If not,
  stop because overlap with the lower image has not been justified.
- For every surviving image of size below 21, allow any of 256
  correction masks whose columns span three dimensions modulo two.
  Integer corrections must meet this test. Search arbitrary sets of
  at most two labels hitting every allowed mask. A hit set forces
  at least 56 visits to some label. Stop if this witness fails.
  This search imposes no interval pattern on the allowed sets.

## Constructive controls

Use the three bit indices 0, 2, 4 for the larger lane budget. For
the smaller budget replace the middle bit by bit 2 minus bit 6.
Use all triples 024, 135, 026, 137, 047, 156, 347, 256 on equal
groups. For separated outputs retain each group's own three bits.
Check the signed operand and correction ranges, every profile and
full W8 products against direct evaluation. Delete an essential
correction and require an observable change.

Also verify the distinct INT4 streaming construction at every
BF16 magnitude up to seven. Check that the signed error f(1) minus
f(2) minus f(3) is ternary, and two native sums on 96 ready channels
fit a word of two signed 16-bit fields even with weight −128.

A smaller admissible code, a wrong product or an overflowing digit
invalidates the corresponding prediction. These checks do not time
the implementation or compare the quantizer with a trained model.
