# Which native products must be read after a scale decision?

[Fixed tests](https://github.com/Vokerlee/tensor-inference-experiments/blob/4019002e8ea72276dca2f23b76ccd1c5168dde2d/data/ordered-join-20261227/README.md) ·
[Compiler](../../../scripts/ordered_join.py) · [Independent checks](../../../scripts/ordered_join_audit.py) ·
[Numbers](ordered-join.json) · [CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52034201870)

**Conclusion.** One read or the sum of two adjacent registers suffices
in all tested cases. On the two panels this reduces the early issue
requirement from four to three and from eight to five compared with
exactly one read per reply. Both schedules still need one late
issue per reply. This study tests a compiler, not elapsed time.

## Test and control

The [earlier check](../2026-12-26-mobile-scale/README.md) established
a different program on an image. Here some coordinates arrive only
with the scale. All panels are generated. Each early issue writes
one native vector. A reply can read a fixed subset of those vectors
and correct the unmatched scalar channels using the original weights.
There is no intermediate repacking of registers. Integer sums are exact.

- The compiler partitions the ordered replies into groups. An issue
  supplies at most k distinct available channels. Saving the first late
  issue requires c omissions. A group of n replies takes u = ceil(nc/k)
  registers. Use one read for a spoke and two for a link between
  neighbors on a path of u registers. A tree per channel selects
  which digits must be exact. The group costs n + u − 1 total reads.
- The independent search admits arbitrary masks. For each register
  subset S it allows at most floor(k |S| / c) replies whose masks
  lie in S. This follows by counting omissions of independent digit
  functions available from native weight directions. It is a relaxation
  that does not require the compiler's grouping or tree structure.
- Of 756 cases the search excluded 315. On all other cases the
  constructed read count attained the relaxed optimum. The audit
  tested 23,558 channel and profile pairs for these cases. Signed
  prefix vectors suffice because a fixed tree solves linear equations
  with integer coefficients and the ordered simplex is their convex
  hull for each sign. Every omitted residual was zero.

## Integer checks

Use 17 generated rows per panel, 256 operand lanes, 128 outputs,
signed W8 coefficients and the prescribed steps. Include range endpoints
and ties. The direct evaluator rounds exact fractions and uses all inputs.
The candidate uses integer quotients and remainders. Tolerance is zero.

| Digits | Ready + late | Issues before reply | Sum of reads | Late lanes | Correct / total | Changed when second read dropped |
|---|---:|---:|---:|---:|---:|---:|
| INT4 | 96 + 224 | 3 | 5 | 224–256 | 8,704 / 8,704 | 2,174 |
| INT8, irregular steps | 224 + 160 | 5 | 11 | 160–256 | 17,408 / 17,408 | 6,526 |

The sum of reads counts mutually exclusive replies. The execution
takes at most two. The negative control with three identity rows
and a sum produces a residual of −14 for four digits equal to seven.
This rules out using invertibility alone to validate digit range.

## Reproduction and limits

With the report present and the scripts from commit `fda2fe12caa00c851d0b896031c58bdc4e8a63e2`, use CPython
3.12.16 with the standard library, assertions enabled, in the repo root.

```sh
python -B scripts/ordered_join_audit.py
diff -u reports/statistics/2026-12-27-ordered-join/ordered-join.json ordered-join.json
```

The comparison file is in this report commit. The input generator and
the implementation of both evaluators are pinned in the code commit.
The mask relaxation is independent of the construction. All checks
share the same native register and omission assumptions. No physical
port, network accuracy, traffic or latency was measured. Reopen if
the actual program can mix registers for free or observe additional
input information before assigning channels.
