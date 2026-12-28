# Discovery and proof under a search limit

[Methods and input capture](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52296171155) · [Bounded search](../../../../scripts/pbqp_discovery.cpp) · [Rebuild the metrics](../../../../scripts/pbqp_discovery_check.py)

For each of two image decoders we fit two disjoint sets of eight
photographs. Within each fit the original full exact solver chooses
the coefficients passed to the next layer. All other methods see the
same layer inputs and graph costs. Each of the 33 layers yields 64
independent channel graphs with nine positions and nine labels.

Start from the best of nine pair descents. Visit children in proposal
index order or by increasing extension bound, breaking ties by index.
Stop expanding new prefixes after the limit, including the root.
For every subtree not processed, retain its entry bound while unwinding
the stack. A skipped branch with a bound at least the incumbent value
cannot hide a strict improvement. Otherwise the minimum skipped bound,
rounded up in integer objective units and clipped to the incumbent,
is a lower bound. Equality proves the returned value. Tied solutions
need not match the label choices of the original solver.

Compare full traversal and limits of 256, 1,024, 4,096 and 16,384.
For every graph the observed final strict improvement in a complete
traversal identifies the first expansion by which an optimum was
available. A zero index means the initial incumbent was optimal.
A solver running with a limit cannot observe this index in advance.
The checker compares all interrupted runs with this breakpoint and
verifies the reported bounds against independently run exact search.

The timed limit is 4,096 expansions per graph. Two warm-ups and twelve
random permutations per layer compare pair descent, the original
exact solver and both new child orders with and without this cap.
Each trial includes the volume score, permutation, guide construction
and search for methods using a guide. Four workers process separate
channels. Timing excludes input collection, proposals, table construction,
validation and file output. The timed stage is a comparison on fixed
graphs, not a measured acceleration of a full export. The exact file
is reloaded and compared with its original calibration output.

Run `python3 -B -S scripts/pbqp_discovery_check.py` from the experiment
root. Each line for a limit gives the number of suboptimal rows, the
number certified, the recovered fraction of the integer cost gap and
the prefix count divided by that of complete search in the same child
order. Timing ratios compare with the original exact solver, using
the same random round index across layers. The two fits are separate
from the [quota study](../consensus/README.md).

## Outcomes

[Verified output](proof.txt) · [Verification run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52296970027)

The 4,096-prefix cap proves the same number of optima with either child
order in each capture. Lower-bound order recovers more total residual
cost than index order at this cap. The gap fractions concern only
the difference between the pair-descent and exact integer costs.
Even finding an optimum is distinct from recognizing it. For example,
in the first TAESD3 fit 66 returned costs miss the optimum, but only
1,002 of the 2,112 have an equality certificate.

| Decoder, set | Pair misses | Remaining ordered / plain | Proved | Gap recovered ordered / plain | Ordered work vs full |
|---|---:|---:|---:|---:|---:|
| TAESD3, 0 | 91 | 66 / 80 | 1,002 | 40.99% / 24.68% | 23.41% |
| TAESD3, 1 | 99 | 70 / 71 | 1,039 | 35.28% / 32.77% | 24.86% |
| TAEF1, 0 | 89 | 58 / 65 | 1,296 | 37.55% / 16.38% | 31.45% |
| TAEF1, 1 | 85 | 51 / 70 | 1,311 | 56.69% / 19.88% | 33.35% |

| Decoder, set | Original exact ms | Ordered capped ms | Plain capped ms | Pair only ms |
|---|---:|---:|---:|---:|
| TAESD3, 0 | 879.17 | 638.61 | 619.80 | 27.61 |
| TAESD3, 1 | 853.54 | 631.08 | 612.48 | 27.72 |
| TAEF1, 0 | 552.83 | 458.91 | 445.97 | 21.11 |
| TAEF1, 1 | 506.34 | 436.89 | 424.28 | 21.02 |

Setup and the local fits still cost time. Across the four captures
the median paired ratio of the original exact time to the capped
ordered time ranges from 1.16 to 1.38. The local search alone was
much faster. Full child sorting was also slower than plain traversal
on these four sets by median time. Each logged method includes its
own initialization costs. Equal integer objective values do not
guarantee byte-identical filters.
