# Can an order fail even if all local spectra are known?

[Vertex orders](../README.md) · [Proof check](../../../../scripts/pbqp_cube.py) · [Compact decoder graphs](../compact/README.md) · [Native replay](../../../../scripts/pbqp_replay_sample.py) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52239581586)

## A distinction between shape and direction

At each vertex choose zero or one of eight unit coordinates. Index the
coordinates by signs $(x,y,z)$ and let $X$ have the eight sign triples
as columns. For the two vectors $u=(xy)$ and $v=(yz)$ we have
$Xu=Xv=0$, $u^Tv=0$ and $\|u\|^2=\|v\|^2=8$. Take $n\ge2$,
$L=8n$, $e=1/(8n^3)$ and $B(w)=LI+(e-L)ww^T/8$. Use $w_i=u$ at
one vertex $d$ and $w_i=v$ elsewhere. For choices $t_i$ minimize

$$
\sum_i [t_i^T B(w_i)t_i+2u^Tt_i]
+L\sum_{i<j}\|Xt_i-Xt_j\|^2 .
$$

Positive definite local blocks make this a squared residual after
adding a constant. Each nonreference diagonal in $B$ is $(7L+e)/8$.
The unaries, pairs, labeled lengths and linear fields are independent
of $d$. Swapping $x$ and $z$ permutes the local Gram blocks into
one another while preserving $X^TX$. Even their centered spectra
including the zero label agree. This permutation does not preserve
the linear term. One score can tell the difference.

For a local Gram block $K$ and field $h$ the maximum decrease from
zero along $-h$ in the unconstrained quadratic is
$(h^Th)^2/(h^TKh)$. The score is zero for a zero field.
Here $K=B(w_i)+L(n-1)X^TX$ and $h=u$, so the scores are $8/e$ at
$d$ and $8/L$ elsewhere. The highest score puts $d$ first.

## Why this order matters

Any nonconstant discrete assignment costs at least $3L(n-1)$,
more than every constant assignment. All nine constant assignments
are strict one-site minima. Only the all-zero assignment improves
on the cheapest nonzero constant, so all $n$ positions must change.

Consider exact elimination of a real suffix with the given factor.
Until $d$ is assigned, set $t_d=-u/e$ and the other free vectors to
zero. This contributes $-8/e$ with $Xt_d=0$. All remaining terms
sum to at most $n(7n+3)+6Ln(n-1)<8/e$. Thus every such prefix has
a negative bound. After fixing $d$, each free ordinary block saves
at most $8/L$. One nonzero choice already costs more than these
savings, while a proper zero prefix still permits a negative bound.

In depth-first search test zero first, prune at equality and start
from zero or the cheapest nonzero constant. The zero assignment is
tested before any other leaf. With $d$ at position $k$ the count
of expanded proper prefixes is $(9^k-1)/8+n-k$. With nine vertices
the two extremes are 9 and 48,427,561. This is a deduction for a
specific bound and a fixed order. The discrete optimum itself is easy.

Run `python3 scripts/pbqp_cube.py`. This check constructs integer
matrices scaled by $64n^3$, tests all discrete assignments, eliminates
one free coordinate at a time with rational arithmetic and compares
both incumbent choices for every possible $k$ at sizes 2 through 5.

## Does the score transfer to real graphs?

Keep the original reference label of each of the 66 development
graphs. Compare descending scores using the reconstructed metric,
stable ties, the same native search and the same incumbent. Set the
score to infinity for a nonzero field and nonpositive curvature
(no such cases here). The shifted control gives each graph the order
of its cyclic predecessor in the same model.

| Model | Rule | Total prefixes | Largest tree | Wins / losses vs volume |
|---|---|---:|---:|---:|
| TAESD3 | Volume | 456,468 | 113,071 | — |
| | Field | 1,524,962 | 259,478 | 1 / 32 |
| | Shifted field | 1,930,412 | 257,762 | 1 / 32 |
| TAEF1 | Volume | 363,104 | 78,668 | — |
| | Field | 892,796 | 165,333 | 2 / 31 |
| | Shifted field | 1,432,126 | 244,461 | 1 / 32 |

The solver matched every stored decision. Volume won on 63 of 66
graphs. Knowing the missing direction can be decisive in the
construction. It does not justify replacing volume on these decoders.
The 4,224-graph schedule still uses the frozen volume rule.

[Raw output](counts.txt) lists counts in sample order. Replay with
`python3 -B scripts/pbqp_replay_sample.py`, following the [archive
instructions](../../../../docs/verification-archives.md). Floating-point
factorization can change counts. No time ratio is inferred.
