# Layer gains and relative filter losses

[Full export](../README.md) · [Earlier search limits](../discovery/README.md) ·
[Calibration and table construction](../../../../scripts/pbqp_recombine.py)

A fixed quota can stop before the solver proves that a returned optimum
is correct. Two different requests for an early stop use different units.

## A fraction of the available improvement

Keep a layer's inputs fixed. For each filter take a feasible baseline B,
a current cost U no greater than B and the minimum L of U and all omitted
subtree bounds. The selected filters attain at least fraction p of the
possible aggregate improvement if

    sum(B-U) >= p * sum(B-L).

Indeed, replacing L by the unknown optima only decreases the right side.
Check this inequality using integers. Never divide by the gain of a filter
on which the baseline might already be optimal.

[Replay](../../../../scripts/pbqp_progress.py) the [same four fits](../discovery/README.md)
at the saved limits, starting every row at 256 expansions. The baselines
are the first intact proposal (zero cost in these coordinates) and pair
descent. The allocator sees the current cost and frontier width, not the
solution of a completed search. The ordered and plain traversals differ
in the order of visiting child labels. Compare stopping each row separately,
advancing all unfinished rows, or advancing at most four with the largest
width or largest width per nominal extra expansion. Width measures allowed
uncertainty. It does not predict the actual benefit of further search.

[The bounds](checkpoints.json) include a lower bound with hindsight.
At each common checkpoint, charge the positive residual of the displayed
test only to rows advancing beyond it. Other rows could only increase
the residual by stopping earlier. Let each advancing row collect its
entire future relief for the cost of just its next increment. Fractional
covering gives a lower bound on payment for that increment. Summing over
checkpoints and adding the mandatory first work cannot overcharge a
schedule because each increment is paid at most once per row. The count
assumes free suspension, with smaller total counts favored.

At the 90% target relative to pair descent, even these lower bounds exceed
98% of full ordered search in the four captures. This conclusion applies
to the archived checkpoints only. It prompted an alternative search.

## A relative error certificate during traversal

[Native implementation](../../../../scripts/pbqp_discovery.cpp) ·
[Paired experiment](../../../../scripts/pbqp_tolerance.py) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52393977899)

Preserve the constant D, the first proposal's squared loss rounded in
units of 10^-12. Let U be a feasible cost in the shifted PBQP table.
With a requested relative excess 1/r discard a subtree if its lower
bound reaches

    T(U) = U - floor(max(0, D+U)/(r+1)).

T is nondecreasing. After any improvement the previous exclusions still
hold. On completion, the integer optimum C is at least T(U). Equivalently
r(U-C) <= max(0,D+C). The r0 control instead uses T(U)=U and requires an
exact result. With 45 selected table entries and one rounded constant,
the discrepancy from the pre-rounding quadratic is at most 23 units
per candidate. For a nonnegative underlying loss, the final real loss
is at most (1+1/r) times the real minimum plus (2+1/r) times 23 units.
This accounts for table rounding alone, not for estimating the quadratic
in floating point or changing the input to a later layer.

Each file covers 33 layers of 64 filters. The two sets of eight calibration
images are disjoint within each decoder. The layer inputs follow exact
export. Each method sees identical inputs on that host. Four workers run
each layer. Timing includes graph setup and search, excluding graph
generation and file writing. Two warm-ups precede twelve shuffled rounds.
Sum layers by round, then take the median of paired ratios. The end-to-end
comparisons elsewhere do not measure exports using these approximate fits.

### Results at a one percent allowance

The table shows expanded prefixes divided by the work at zero tolerance
on the same traversal. The time column divides the original exact solver's
graph stage by the tolerant one. All 12 paired ratios exceeded one on
each fit. The last column reports the worst observed excess relative to
the optimum shifted loss of one filter.

| Decoder | Calibration | Fraction of expansions | Graph stage ratio | Worst excess |
|---|---|---:|---:|---:|
| TAESD3 | 0 | 45.92% | 1.206 | 0.878% |
| TAESD3 | 1 | 51.87% | 1.161 | 0.950% |
| TAEF1 | 0 | 34.39% | 1.191 | 0.957% |
| TAEF1 | 1 | 31.60% | 1.175 | 0.998% |

Pair descent alone remains cheaper. Against its outputs the relevant
comparison is whether any single filter can violate the requested loss
limit. At one tenth of a percent the median stage ratios against the
original exact solver ranged only from 1.001 to 1.016. At ten percent
the search retained less than five percent of expansions but saved
far less wall time, since each method still builds the guide.
The two calibration sets ran on EPYC 7763 for TAESD3 and EPYC 9V45
for TAEF1. This is not a hardware comparison.

## Reproduction

Run from the experiment repository with Python 3.12.

    python -B -S scripts/pbqp_progress.py reports/statistics/2026-12-28-pbqp-export/tolerance/checkpoints.json
    python -B -S scripts/pbqp_tolerance_check.py

To regenerate the first study use the [checkpoint capture](../../../../.github/workflows/pbqp-discovery.yml).
The [relative-loss workflow](../../../../.github/workflows/pbqp-tolerance.yml)
captures the second study and checks every assignment against the original
integer tables. Input hashes can vary when arithmetic changes between hosts.
Machine, compiler and software records accompany [TAESD3](taesd3/) and
[TAEF1](taef1/).

## Which channel weights must the fit support?

[Check 29](../../../../scripts/pbqp_group_loss.py) answers this question
without retraining or changing any table. It treats each layer separately.
Let b be the individually optimal rounded total loss and g the excess of
the chosen filter. A one-percent budget assigns margin z = 100g − b.
A positive sum of margins violates the specification.

- For any nonnegative weighting, every individual margin must be
  nonpositive. This is sufficient by summation and necessary by
  concentrating on one channel.
- For any subset of k filters, sum the k largest margins. This is the
  largest violation, irrespective of how a later application forms groups.
- For weights between 1 and H, the worst contribution of a filter is
  max(z, Hz). A fit passes for every such weighting if and only if the
  sum of these contributions is nonpositive.

Replacing one filter by its exact solution reduces this last sum by
max(z, Hz) + b. Take the largest savings first. The shortest prefix that
meets the target uses the fewest substitutions at unit cost. These are
retrospective counts requiring the exact optimum. They do not predict
how to find the required filters cheaply. The inputs and proposals are
fixed throughout. Refitting later layers creates new graphs.

    python -B -S scripts/pbqp_group_loss.py
