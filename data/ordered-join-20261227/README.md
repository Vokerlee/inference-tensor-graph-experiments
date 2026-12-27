# Register and digit test for an unfinished matrix input

Fixed on 27 December 2026 UTC before the first execution.
This is a finite program and converse check. The
[earlier projection](../../reports/statistics/2026-12-26-mobile-scale/README.md)
had a freely selectable early channel set. Here only part of
the input has arrived. No checkpoint data are reused.

## Claim and rejection rules

One matrix issue combines K byte lanes with their original
weight vectors. Each of r possible replies must omit c of
the k distinct available channels to save one late issue.
Store each early result as one vector. Read sets are fixed
per reply. No free mixing before reads. The prediction is
that the minimum early count is ceil(rc/k) and that at every
feasible budget an optimal sum of read counts can be reached
using singles and adjacent pairs. A sum counts all possible
replies. One execution reads only its selected registers.

1. For 1 through 6 replies, every issue budget 1 through r,
   and all 1 ≤ c ≤ k ≤ 8, check against arbitrary read subsets.
   Independently enumerate which replies can be assigned each
   read mask, ignoring operand range and allowing unlimited linear
   decoding. For any set of registers, the replies confined to
   it cannot demand more omissions than its capacity. Reject
   the proposed optimality certificate if these necessary tests
   admit even one cheaper set of reads. They are a relaxation,
   not a generic sufficient condition.
2. Check the actual channel construction at all vertices of the
   ordered, same-sign digit domain. For each case include both
   signs, zero and every prefix of maximal digits. Require integral
   register operands and residuals within the original range.
   The intermediate sum of two predictions may be wider.
3. Exercise K = 256 and 128 outputs with signed W8 coefficients.
   One panel has 96 ready and 224 late channels, four INT4 shifts.
   The other has 224 ready and 160 late channels, eight INT8
   choices. Predict respectively 3 and 5 early issues, 5 and 11
   total reads, and one late issue in every case. The one-read
   alternatives require 4 and 8 early issues. Inputs are in
   sixteenths of a unit with maximum magnitude 16 times the
   positive digit limit M. Steps in those units are 16 times
   2^t and (16+t) times 2^t respectively, starting at t = 0.
   Use nearest ties to even. Compare every integer result with
   direct evaluation on the same inputs and weights.
4. Force a missing member of a pair and require a changed output.
   Test the four-row interpolation matrix consisting of three
   identity rows followed by their sum. Matching the first three
   equal maximal inputs must overflow the correction range for
   the fourth. This is a separate saturation stress test.

Stop on any contradiction. Do not infer trained-network quality,
realized speed, energy, or a cycle cost from these inputs.
