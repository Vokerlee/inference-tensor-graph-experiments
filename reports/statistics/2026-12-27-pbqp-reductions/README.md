# Does label elimination remove the residual search advantage?

[Original fixed-loop timing](../2026-12-27-pbqp-repeated/README.md) ·
[Guide construction](../2026-12-27-pbqp-squares/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

Removing dominated and redundant alternatives helps the split search.
Four-worker residual search still completed the entire file 3.98×
and 3.34× faster on these two hosts with identical assignments and
bytes. The reduced split code iterates through variable domains.
These ratios do not supersede the **2.23× and 2.21×** against the
earlier fixed-loop implementation. The CPUs, fitted files and loop
bodies can all change between studies.

## Stronger table-based control

For label a at position i, consider replacing it by another surviving
label b without changing any neighbor. Let D_j be the current set of
labels at j. Index each edge with i first, transposing the table when
needed. The cost decrease is bounded below by the
[Goldstein elimination criterion](https://doi.org/10.1016/S0006-3495(94)80923-3):

```text
unary(i,a) - unary(i,b)
+ sum over j adjacent to i of min over t in D_j [edge(i,j,a,t) - edge(i,j,b,t)].
```

A positive bound proves that no minimum uses a. A zero bound alone
does not suffice for strict dominance. For literal duplicates with
identical unary and incident entries, keep the smaller index. Drop
one eligible label at a time and repeat passes until stable. Now
enumerate triples over surviving labels only. The unreduced control
uses exactly the same loops with all nine labels enabled. Both
controls and residual search use the same nine descent starts.
The residual algorithm uses its usual duplicate check. It requires
the proposal geometry in addition to the integer tables.

## Complete fits

Use the [same protocol](../2026-12-27-pbqp-repeated/README.md)
with three methods per decoder. Fix the model and eight encoded
photos. Refit all layers and write the file in each trial. Shuffle
the methods within each round with seed 5914. Discard round zero,
which also includes reduced-domain checks. After each timed fit
reload the 524,108-byte file and check its calibration output.
Require matching file and assignment digests across all 18 fits
on each machine. Both checks passed.

| CPU, model | Method | Search with setup, s | Entire writer, s |
|---|---|---:|---:|
| Xeon 8573C, TAESD3 | Split | 84.251 | 101.641 |
| | Reduced split | 66.362 | 83.755 |
| | Residual | 3.523 | 21.063 |
| EPYC 9V74, TAEF1 | Split | 97.432 | 124.714 |
| | Reduced split | 71.629 | 98.338 |
| | Residual | 2.442 | 29.408 |

Cells are medians of five measurements. The paired ratios of
reduced split time to residual time for the complete writer ranged
from 3.959 to 4.046 for TAESD3 and 3.331 to 3.394 for TAEF1.
These ranges cover the five measured rounds only. For the search
stage alone, including setup, the median paired ratios were 18.85
and 29.31. The complete writer includes the statistics, proposal
generation, table construction and serialization that bound the
overall benefit. None of these ratios measures decoding speed.

[TAESD3](taesd3/export.json) · [TAEF1](taef1/export.json) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52161934701) ·
[Solver](../../../scripts/pbqp_recombine.cpp) ·
[Timing](../../../scripts/pbqp_order_writer.py) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/e1dccbeab294428fa803a812920a5680f3e8715e/.github/workflows/pavt-reductions.yml).
