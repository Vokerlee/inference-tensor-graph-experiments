# Fit a filter from its residuals

The command below solves the nine-position, nine-choice instance used
in the paper. It accepts a vector of prediction errors and the change
that each candidate would make at each position. The runtime of the
decoder and the way it stores weights are independent of this command.

## Run without a model

Use the extracted PBQP verification archive or the experiment repository.
The adapter needs Python 3.12, NumPy 2.5.4, GCC 13 and OpenMP on Linux.
It builds the native solver in a fresh temporary directory.

    python -B scripts/pbqp_fit.py

The example uses nine private residual components and one shared
component. Each position can raise or lower the shared error. The
adapter enumerates all 19,683 distinct choices in this example to
check its exact and one-percent results. It also recovers the same
residuals from convolution patches and verifies an exact zero loss. The example is a correctness
test. The real model measurements use the separate export workflow.

## Supply your own arrays

Use one row per calibration patch, with P rows. Let X have shape
(P, 9, 64), with features in convolution order. Let target be a
length-P vector of desired preactivation outputs with the bias removed.
Let W have shape (9, 9, 64). W[i, a] is the proposed vector of
coefficients for tap i and proposal a. Every proposal must already be
representable in the target format. Make label 0 your reference at
each tap, and generate the input as follows.

```python
import numpy as np

from scripts.pbqp_fit import prepare

np.savez("filter.npz", **prepare(X, target, W))
```

For squared residuals in another application, supply residual[P] and
changes[9,8,P] directly. They must be additive. A nonlinear operation
between the summed contributions and the measured error generally
invalidates this model. Use trusted arrays and moderate dimensions.
This adapter materializes all changes for clarity. The full exporter
computes the same inner products from patch statistics.

    python -B scripts/pbqp_fit.py filter.npz > exact.json
    python -B scripts/pbqp_fit.py filter.npz --reciprocal 100 > bounded.json

Read `labels` in original tap order. The `order` field is only the order
used for search. Reconstruct the coefficients and check the direct loss.

```python
import json
from pathlib import Path
import numpy as np

answer = json.loads(Path("bounded.json").read_text())
X, target, W = (np.asarray(a, dtype=np.float64) for a in (X, target, W))
selected = W[np.arange(9), answer["labels"]]
prediction = np.einsum("pic,ic->p", X, selected)
np.testing.assert_allclose(np.mean((prediction - target)**2),
                           answer["direct_mse"], rtol=1e-8, atol=1e-10)
```

For this check use the same float64 arrays as in preparation. The
objective divides the squared norm by P. The output includes the
rounded reference loss, the lower bound and the selected loss in
units of 10^-12. With exact search the last two agree. A positive
reciprocal r allows relative excess at most 1/r when the optimal
rounded loss is positive. For a nonpositive rounded optimum the
search must attain that optimum. The direct MSE can differ from
the rounded result. See the [rounding and stopping checks](../reports/statistics/2026-12-28-pbqp-export/tolerance/README.md).

The solver refuses unsupported numerical ranges. A common rescaling of
all residuals and changes preserves the minimizers before table rounding,
but defines a new rounded problem. Do not silently compare certificates
on different scales or report an optimality claim for the output image.

## Audit a bound independently of native search

Use the original arrays and the report saved above. Keep the same
NumPy installation and BLAS settings for conversion of floating
inputs to the integer problem. The verification itself needs no
compiler. Run these commands from the archive root.

    python -B scripts/pbqp_integer_check.py --input filter.npz --answer exact.json
    python -B scripts/pbqp_integer_check.py --input filter.npz --answer bounded.json --reciprocal 100

The checker reconstructs the integer graph, reprices the reported
labels and tests the lower endpoint on the **whole** assignment
space, including labels the native search may have discarded.
Its printed bounds exclude the constant reference offset in the
fitting report. No native prefix count or numerical factor is used.
The comparison covers the rounded graph only. Keep the table, the
324 within-site integers and the reference offset if the arrays
may be converted by a different floating-point implementation later.

For the 66 real development graphs already encoded in the archive run

    python -B scripts/pbqp_integer_check.py

The [independent replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52418410863)
confirmed every stored minimum. Python integers avoid overflow. A
nonpositive pivot, a nonexact division or exhausting the default limit
of two million expanded prefixes per graph stops the check without a
certificate. Large or ill-conditioned instances can exceed that budget.
This check is intended for audits outside the timed export path.

The verifier writes four times the integer energy as a quadratic
form in a constant and the nonreference label indicators. Increasing
a diagonal term and decreasing its linear coefficient by the same
amount preserves every binary cost. Unassigned indicators are relaxed
to real numbers. At each cut, minimizing this form over the remaining
variables gives a lower bound. The checker uses
[integer-preserving elimination](https://doi.org/10.1090/S0025-5718-1968-0226829-0)
to evaluate these bounds exactly. It discards a prefix only if no
integer strictly below the claimed threshold can occur beneath it.
