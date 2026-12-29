"""Exercise the layer interface on archived graphs and patches with known truth."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pbqp_fit import build, example, fit, fit_layer, prepare, solve_rows


def development(solve):
    root = Path(__file__).resolve().parents[1]/"reports/statistics/2026-12-28-pbqp-geometry/compact"
    for model in ("taesd3", "taef1"):
        with np.load(root/model/"sample.npz", allow_pickle=False) as source:
            graphs, blocks, target = (source[k] for k in ("tables", "blocks", "target"))
        # The samples store relative costs only. Require exact solutions.
        args = np.ascontiguousarray(graphs), np.ascontiguousarray(blocks), np.zeros(33, np.int64)
        serial = solve_rows(solve, *args, 1, 0)
        assert [x["selected_units"] for x in serial] == target[:, 20].tolist()
        assert all(x["lower_units"] == x["selected_units"] for x in serial)
        for workers in (2, 3, 4):
            assert solve_rows(solve, *args, workers, 0) == serial
        print(model, len(serial), "exact graph costs, labels and counts match with 1 to 4 workers")


def patches(solve):
    # A convolution representation of the bounded example with different
    # targets. It is an interface test, not a decoder measurement.
    r, z = example()
    x = np.zeros((10, 9, 64))
    for j in range(9):
        x[:, j, 0] = z[j, 0]
    w = np.zeros((4, 9, 9, 64))
    w[:, :, 1::2, 0] = 1
    w[:, :, 2::2, 0] = -1
    y = np.stack([-r, r, r*0.5, -r*2], axis=1)
    for reciprocal in (0, 100):
        batch = fit_layer(solve, x, y, w, 4, reciprocal)
        for i, row in enumerate(batch):
            single = fit(solve, **prepare(x, y[:, i], w[i]), reciprocal=reciprocal)
            assert row == single
    with Path("layer.npz").open("xb") as stream:
        np.savez(stream, patches=x, targets=y, weights=w)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        native = build(work)
        development(native)
        patches(native)
