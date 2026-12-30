# Selecting a square return after the weight bank is known

[Source codes](../../reports/statistics/2026-12-27-dense-operands/README.md) · [Reader controls](../../reports/statistics/2026-12-30-grouped-banks/README.md) · [Checker](../../scripts/verify_square_return.py)

## Frozen decision

Use the same ten 128 by 128 signed four-bit convolution banks.
A local four-site square has sixteen transformed dots. Each issue
must carry two of them with an encoder after 128 products and
ordinary wraparound addition of the next 128. Only one 32-bit
word leaves each output column. The pairing and ordering must be
common to all output columns, but can be chosen for each bank.

1. For a peak of six, the full-range code should match direct
   correlation exactly. A plain 16+16 shift should fail for at
   least one legal synthetic input and the wrong parity reader
   should fail on a legal odd dot. Reject a design if its
   claimed domain has a mismatch.
2. On trained weights, expect all ten to support the peak of six
   using only a single shift per issue shared across columns.
   If so, withdraw the need for the full-range code on these banks.
3. At peak fifteen expect at least one rejection of uniform
   16+16, and at least one rescue by selecting the shift and
   pairing together. Report any failures of both predictions.

Obtain the exact individual worst-case magnitude of every transformed
dot for a common activation peak from one through 31. Four signed
sites and independent channels can realize it. Use this to compute
the maximum peak certified by each of the following rules.

- Two raw signed halves of sixteen bits.
- A signed raw prefix and suffix with a common shift per issue.
- A prefix residue modulo 65535 and signed 16-bit suffix, if every
  final spatial answer fits the symmetric radius 32767.
- A mixed radix for the two complete raw intervals per column.
- The same with the prefix optionally reduced modulo one plus twice
  that output column's maximum absolute spatial value. The suffix
  is still added without modification.

The last two rules charge one encoder and a quotient at the endpoint
with column-dependent constants. They bound rectangular sets of
values. Their failure does not rule out an encoder using correlations.
Test all candidate pairings by exact matching. The first failing peak
and the compatibility masks permit independent checks. Exercise
every selected plan at its maximum certified peak against direct
correlation and verify the full-range code at six, including signs,
endpoint patterns, a fixed pseudorandom control and full-weight
stress. No retraining, task accuracy, wall-time or accelerator
throughput prediction is involved.
