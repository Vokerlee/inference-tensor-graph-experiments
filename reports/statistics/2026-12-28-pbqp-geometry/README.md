# Which vertex order reduces exact search on residual graphs?

[Which schedule survives a calibration change?](latent/README.md)

[Fixed order races and channel-specific scheduling](races/README.md) ·
[Recover the bound with 324 extra entries](compact/README.md) ·
[Input problems](../2026-12-27-pbqp-squares/README.md) ·
[Application map](../2026-12-27-pbqp-applications/README.md)

[Why the entire local spectrum can still be insufficient](contrast/README.md)

## Result

Vertex order can change the work of exact search by two orders of magnitude
at identical costs and assignments. Dispersion alone gives an unstable
order. A log determinant discounts repeated label directions. Freeze this
choice for a separate test on the other output channels. These 33 graphs
per checkpoint are development data throughout.

## What the five runs share

Each solver reads the same saved integer graph and guide for one channel
per convolution. Every graph has nine vertices with nine labels before
alias elimination. Each implementation checks the 30 stored fields for
the best intact proposal, the descent solution and the exact solution,
including the three objective values and nine labels for each result.
Timings below are medians over shuffled repetitions after a warm-up.
Read times only within a run. Node counts are recursive entries, including
the root but excluding final labels evaluated at depth nine.

## Prefix evaluation

After assigning earlier labels, let `a` denote the sum of the reference
and earlier contributions on the eight coordinates settled by this
vertex. For each alternative `v`, expand `||a+v||²`. Store the square of
`v` and twice its inner product with the reference in the unary entry.
Twice its inner product with each earlier alternative goes into the
corresponding pair entry. The common `||a||²` is now evaluated once.
Carry out these changes **after** shifting the integer correction minima.
Some intermediate entries can be negative, so compare only the completed
bound with the incumbent.

The [folded kernel](../../../scripts/pbqp_folded.cpp) preserved all
2,304,546 and 1,069,067 visits respectively. On four workers, median
time for the 33 graphs changed from 60.34 to 43.13 ms for TAESD3 and
29.96 to 20.58 ms for TAEF1. This includes folding but starts with
prepared guides. [Raw results](fold/folded.json) · [Host](fold/host.txt) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52199448603).

## Geometry of candidate orders

Keep the initial incumbent from the physical order. On a strict
improvement retain the lexicographically earliest optimal assignment in
the original vertex numbering. Permute the guide and restore triangular
support by a right orthogonal transformation followed by integer rounding.
The corrections are rebuilt from the unchanged integer costs. Timings
include this extra factorization for the reordered guides. The pilot
does not require timing comparisons across different hosts.

- [Pivot rules](../../../scripts/pbqp_pivot.py) · [Search](../../../scripts/pbqp_pivot.cpp) ·
  [Raw results](pivot/pivot.json) · [Host](pivot/host.txt) ·
  [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52201002624).
- [Geometric rules](../../../scripts/pbqp_geometry.py) ·
  [Raw results](geometry/geometry.json) · [Host](geometry/host.txt) ·
  [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52201349756).

For each vertex center the nine label vectors, including the zero
reference. Let G be their 9 by 9 Gram matrix. Rank by decreasing
log det(I + G / t) with t the mean squared centered norm over all 81
labels, floored at one in the saved integer units. The trace ranks by
total squared spread. The conditional score projects away the span of
other unassigned vertices with a ridge, then ranks by squared spread.
The distance variant replaces squared distances by Euclidean distances.

| Run and ordering | TAESD3 visits | Maximum | TAEF1 visits | Maximum |
|---|---:|---:|---:|---:|
| Pivot, physical | 2,304,546 | 700,388 | 1,069,067 | 256,019 |
| Pivot, reversed | 43,440,552 | 37,838,952 | 1,343,395 | 630,961 |
| Pivot, least spread first | 165,653,909 | 48,291,985 | 213,043,446 | 48,427,223 |
| Pivot, fewest distinct first | 2,304,546 | 700,388 | 1,069,067 | 256,019 |
| Geometry, physical | 2,304,546 | 700,388 | 1,069,067 | 256,019 |
| Geometry, greatest spread first | 2,074,327 | 1,494,735 | 393,649 | 101,964 |
| Geometry, volume | 456,519 | 113,073 | 264,252 | 51,571 |
| Geometry, conditional | 404,849 | 113,073 | 230,346 | 42,395 |
| Geometry, conditional distances | 18,907,384 | 18,520,893 | 244,989 | 42,395 |

In the geometry run with four workers, physical, volume and conditional
orders cost 22.52, 11.53 and 17.30 ms on TAESD3 and 11.20, 9.09 and
14.75 ms on TAEF1. Conditional ordering saved the most visits but its
matrix updates outweighed this advantage. Ranking by trace reduced
total visits on TAESD3 yet produced one graph with 1,494,735 visits,
increasing elapsed time to 37.41 ms.

## Unsuccessful alternatives

- [Recentering](../../../scripts/pbqp_translate.py) moved the reference
  by a conditional-gradient iteration and rebuilt the corrections.
  One step increased TAESD3 visits to 174,620,385. Even 64 steps
  required 4,466,148. [Raw results](center/center.json) · [Host](center/host.txt) ·
  [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52197955427).
- [Branch donation](../../../scripts/pbqp_donations.py) split the
  remaining disjoint subtrees at a fixed quota. On this host four
  workers with quota 8,192 took 66.86 and 32.98 ms, against 61.65 and
  27.67 ms without donation. The subtrees have separate incumbents.
  Revisit this tradeoff for larger worker pools or batches with idle
  workers. [Raw results](donate/donations.json) · [Host](donate/host.txt) ·
  [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52198655878).

## Reproduction

The linked runs supply the exact build commands and package versions.
The archives store each trial and per-graph count. For the first three
procedures a key is workers followed by steps, quota, or fold switch
respectively. The two order runs also store the actual permutations
in physical indices. All timing arrays are in nanoseconds.
