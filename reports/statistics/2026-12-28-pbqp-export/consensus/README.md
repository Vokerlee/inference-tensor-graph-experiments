# Selecting local PBQP results for exact verification

[Export study](../README.md) · [Capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52294464204) · [Implementation](../../../../scripts/pbqp_consensus.py) · [Check](../../../../scripts/pbqp_consensus_check.py)

Run `python3 -B -S scripts/pbqp_consensus_check.py` from the experiment
root. Each of the two models has two independent fits on disjoint
sets of eight calibration photographs. The models share the image
sets. Each fit yields 33 layers with 64 output channels per layer.
Within a fit all methods receive the same input tensors. Exact
assignments determine the input to the next layer. The experiment
compares local decisions and graph processing time under fixed inputs.

Each channel graph has nine starting assignments, one per rotation.
After single-position descent and best strict pair updates to
convergence, accept the answer when the nine final **costs** agree.
Otherwise solve the original problem by exact residual search.
The log also records whether all nine resulting coefficient vectors
coincide. Repricing each local assignment independently tests the
reported costs against the original integer graph during capture.

We charge the selective method for volume ordering, the full
factorization for all 64 channels and the local fits, even for
disputed channels that subsequently enter exact search. Four CPU
workers process independent rows. Each layer has two warm-up rounds
and twelve random permutations of the three methods. Sum times
over the layers by round index. Medians use those twelve sums.
The comparison excludes proposal generation and file operations.
The exact file was reloaded and compared with its pre-export output.
No selective file quality or wall-clock export speedup follows.

For a control, call the exact solver on as many channels per layer as
the rule, drawing without replacement uniformly among the 64. If a
layer has d disputes, each positive gap from pair descent survives
with probability (64 − d)/64. The checker sums the resulting exact
expectations. No random samples or learned thresholds are involved.

## No unanimous graph

All four captures used the same nine starting rotations. Each contained
2,112 channel graphs. The final costs differed in every graph, so the
unanimity rule bypassed zero proofs. Its median paired stage overhead
relative to solving all graphs directly was 2.55%, 2.27%, 3.24% and
3.69%, in table order below. All 48 paired trials favored direct exact
search. The local search alone was substantially cheaper.

| Model, set | Pair misses | Pair ms | Selective ms | Exact ms |
|---|---:|---:|---:|---:|
| TAESD3, 0 | 91 | 37.80 | 1,163.47 | 1,133.14 |
| TAESD3, 1 | 104 | 37.81 | 1,107.75 | 1,082.42 |
| TAEF1, 0 | 89 | 31.74 | 791.95 | 767.18 |
| TAEF1, 1 | 85 | 31.31 | 756.50 | 728.09 |

## Spend sixteen proofs per layer

[Quota replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52295677711) · [Raw output](proof.txt) · [Standalone check](../../../../scripts/pbqp_proof_quota.py)

This comparison reuses the recorded graphs after the failed unanimity
test. Before running it we fixed sixteen checks per layer and the
normalized margin between the two best runs as the primary score.
Let p and s be the two smallest final costs including duplicates,
w the largest, b the best intact and o the exact optimum.
The primary rule prefers smaller (s − p)/max(1, w − p).
Controls prefer smaller s − p, larger b − p, larger w − p or lower
channel indices. Ties use lower channel indices. The oracle takes
the largest p − o, accessible only after running the exact solver.
A uniform subset recovers 25% of both the count and the summed
positive gap in expectation.

| Model, set | Primary hits | Primary gap recovered | Progress hits | Progress gap recovered | Oracle gap recovered |
|---|---:|---:|---:|---:|---:|
| TAESD3, 0 | 24 | 32.13% | 21 | 40.51% | 100% |
| TAESD3, 1 | 30 | 33.52% | 31 | 47.11% | 99.49% |
| TAEF1, 0 | 18 | 33.40% | 29 | 73.56% | 100% |
| TAEF1, 1 | 28 | 59.42% | 34 | 72.81% | 99.97% |

A hit is a checked channel with p > o. The gap column is the sum of
p − o on checked channels divided by its sum on all channels.
The primary rule missed most failures and sometimes recovered fewer
than the expected number from a uniform subset. The progress control
b − p recovered more aggregate gap than the primary rule in all four
sets, and took 25.81%, 30.81%, 31.85% and 26.02% of the original
exact expansion counts. Its apparent advantage is exploratory.
Work counts exclude ordering, factorization and local fits. Neither
quantity is a model-level quality measure.

Run `python3 -B -S scripts/pbqp_proof_quota.py` from the experiment
root. Each line in the log gives the hit count, its share of misses,
the gap fraction and the expansion fraction at sixteen proofs.
The tail is the exact probability of at least as many hits under
independent uniform subsets within layers. It has no adjustment for
the other scores, quotas or data reuse. The last seven numbers are
gap fractions at 1, 4, 8, 16, 32, 48 and 64 proofs per layer.

## A limitation of all such rules

Number n vertices and n labels from zero with n ≥ 4. At vertex i,
distinguish target i and fallback (i+1) mod n. Let j count target
labels and add one penalty for every other label except the fallback.
Compare the following two objectives before the common penalty.

- Hidden error: n − j + 2j(n − j).
- Correct local result: n + (n − 2)j + j(n − j).

Both are sums of squares of affine functions of label indicators.
In particular, j(n − j) counts disagreeing pairs of target indicators.
The two costs agree when j is zero or one and both increase through
j=2. Any constant-label start has one target. Every single-site sweep
moves to the same all-fallback assignment under both objectives.
No pair update leaves this point. It is optimal only in the second
case. The first requires changing all n labels to improve.

Put one hidden error among N otherwise correct rows. A selector sees
initial costs, accepted moves, final solutions and the results of
completed exact tests. It cannot inspect other table entries.
Following the path of unsuccessful tests for fixed random choices
visits at most k locations with a budget of k tests. Averaging over
those choices leaves some location with detection probability at
most k/N. Uniform sampling attains k/N everywhere. Improvements over
this worst case require information or assumptions beyond the
recorded summaries.
