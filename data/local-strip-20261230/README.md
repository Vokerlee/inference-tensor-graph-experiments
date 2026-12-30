# Exact local convolution control

The [paired circuit](../../reports/statistics/2026-12-30-strip-service/README.md)
uses two input strips. Its local competitor is allowed to change
interpolation points by tap row and to spend additional multiplications.
Freeze the following arithmetic check before running it.

- For one strip the candidate consists of exactly ten whole returns of
  two groups of 128 products each. Both input and weight entries cover
  the integer interval from −8 to 8. Predict byte operands and a signed
  32-bit numerator divisible by 120.
- Check every input, tap and output coefficient against valid direct
  cross-correlation with no tolerance. The candidate must work for all
  inputs. A failure at a single basis pair or an unsafe bound rejects it.
- Repeating the test with one endpoint correction removed must fail.
  The unsplit endpoint feature must exceed a byte even at peak six.
- Stop after the identity and interval certificates. This test can
  supply a feasible upper bound. It cannot certify optimality, latency,
  application accuracy or original execution on a processor.
