# How many search orders protect every graph?

[Search and scheduling](../README.md) · [Count matrices](../taesd3/races.json) ·
[Second decoder](../taef1/races.json) · [Portfolios and lower witnesses](covers.json) ·
[Optimizer](../../../../../scripts/pbqp_cover.py) · [Verifier](../../../../../scripts/pbqp_cover_check.py)

## Result

A portfolio is a set of independent fixed orders. Ideal rounds equal
the fewest expanded proper prefixes among its members. Divide by the
best count over **all 32 fixed orders on that graph**. This denominator
stays fixed when the portfolio also includes the order computed from
the graph's volume scores. That order can be outside the library.
Use all 33 × 64 graphs for each decoder on the replacement inputs.

| Allowed multiple on every graph | TAESD3 fixed | TAESD3 with volume | TAEF1 fixed | TAEF1 with volume |
|---|---:|---:|---:|---:|
| 1 | 31 | 31 | 32 | 33 |
| 2 | 14 | 5 | 18 | 8 |
| 4 | 7 | 3 | 9 | 3 |

These are exact minimum counts. The volume columns **require** that
order and count it as one slot even when it helps no further. At
factor one on TAEF1, omitting it is better. A slot compares one
traversal rule, with no charge for setup or cancellation. These
counts are neither worker recommendations nor measured speedups.

## General criterion

For a fixed factor, give graph g the set of library indices whose
prefix count on g meets its budget. A fixed portfolio works on all
graphs exactly when it intersects every such set. With a compulsory
adaptive rule, discard graphs it covers and apply the same criterion
to the remainder. For p independent fixed workers and b bits of advice
that may depend on the complete graph, p times 2^b available fixed slots
are necessary and sufficient to accommodate a covering set. Necessity
follows by union across messages. For sufficiency, split the set into
groups of at most p and send the index of a qualifying group. This
is an information bound. Finding that group can itself be expensive.
There is no other graph-dependent input to the fixed-order scheduler.

### A lower bound that fits on one line

With volume at factor two for TAEF1, the following seven graphs in
flattened zero-based order admit the respective sets of fixed backups.

| Graph | 299 | 460 | 750 | 808 | 761 | 105 | 1892 |
|---|---|---|---|---|---|---|---|
| Qualifying IDs | 20 | 17 | 14 | 3 | 0, 13 | 5, 15, 22 | 6, 11, 24, 31 |

No two sets intersect. Seven backups are necessary. IDs
0, 3, 5, 6, 14, 17, 20 together with volume cover all 2,112 graphs.
TAESD3 needs four backups, with disjoint witnesses at 83, 312, 481
and 1259. The corresponding sets are {20}, {17}, {14}, {0, 26}.
Together with volume, the four IDs 0, 14, 17, 20 suffice.

Without the adaptive rule the 18 lower witnesses for TAEF1 also
have disjoint sets. For TAESD3 a subset of 19 constraints jointly
excludes every choice of 13 library orders. See `contrary` in the
record. The index of layer i and output channel c is 64i + c.

## Limiting peak relative work versus total work

| Portfolio | TAESD3 worst | TAEF1 worst | TAESD3 sum | TAEF1 sum |
|---|---:|---:|---:|---:|
| Four fixed, minimum sum | 20.768 | 29.076 | 36,702,508 | 21,569,342 |
| Four fixed, minimum worst ratio | 5.879 | 8.667 | 43,266,926 | 29,049,977 |
| Volume alone | 7.350 | 57.046 | 25,026,082 | 16,265,266 |
| Volume with three fixed, minimum worst ratio | 2.371 | 2.944 | 22,125,526 | 14,828,315 |

Ratios are rounded for display. Minimax portfolios need not minimize
the sum among ties. A large relative loss on a small graph can contribute
little to the sum. All choices of fixed subsets above are retrospective.
One online volume score per graph is available before traversal.

Freezing the four-slot choices on the **other** decoder gives a more
demanding comparison. Four transferred fixed orders have worst ratios
13.995 and 29.076 on TAESD3 and TAEF1. With the local volume rule
and three transferred backups the ratios are 6.365 and 3.061.
Then 12 and 17 graphs still exceed factor two. Transferring a set of
orders does not transfer the measured bound. Both models were known
during method development.

## Reproduction

From the experiment root, with the Python standard library, run

```sh
python3 -B scripts/pbqp_cover.py
python3 -B scripts/pbqp_cover_check.py covers.json
cmp covers.json reports/statistics/2026-12-28-pbqp-geometry/races/coverage/covers.json
```

The optimizer branches on a smallest qualifying set and removes
redundant constraints. Binary search uses actual rational ratios.
For a fixed slot budget the lower certificate rules out *strictly*
smaller ratios. For a fixed ratio it rules out one fewer slot.
The verifier rebuilds qualifying sets directly, branching instead
on inclusion or exclusion of a column. It checks every upper witness
on every graph. It does not rerun or time any search.
[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52222902700) ·
[Environment](environment.txt).
