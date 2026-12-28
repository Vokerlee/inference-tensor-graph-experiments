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
