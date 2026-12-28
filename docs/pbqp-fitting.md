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
