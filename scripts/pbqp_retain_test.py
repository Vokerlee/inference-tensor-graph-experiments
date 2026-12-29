"""Check a captured layer and exact decisions on both sides of a tolerance."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pbqp_retain import audit, build, inputs, repair


ROOT = Path("reports/statistics/2026-12-28-pbqp-export/compact/taef1")


def example(solve):
    graphs = inputs(ROOT/"layer.npz")
    capture = json.loads((ROOT/"retain-0.json").read_bytes())
    layer = capture["layers"][capture["example"]]
    assert sha256(graphs[0]).hexdigest() == layer["sha256"]
    result = json.loads((ROOT/"answer.json").read_bytes())
    answer = audit(graphs, result, 100)
    assert answer == dict(filters=64, minimum=6, replaced=[2, 12, 14, 19, 20, 33])
    for i, row in enumerate(result):
        u, c, lo, hi, distance = layer["values"][i]
        assert int(np.sum(graphs[3][i] != row["labels"])) == distance
        assert lo <= c <= hi <= u
    print("captured layer", answer)
    serial = repair(solve, graphs, 1, 100)
    assert serial == repair(solve, graphs, 4, 100)
    assert audit(graphs, serial, 100) == answer


def boundary(solve):
    # Independent, orthogonal increments. The baseline is the global
    # minimum. An alternative may lie exactly at the allowed excess.
    tables = np.zeros((4, 2997), np.int64)
    unary = tables[:, :81].reshape(4, 9, 9)
    unary[:, :, 1:] = 500
    unary[:, 0, 1:4] = [1, 10, 11]
    blocks = np.zeros((4, 9, 36), np.int64)
    i, j = np.triu_indices(8)
    blocks[:, :, i == j] = 2*unary[:, :, 1:]
    incumbent = np.zeros((4, 9), np.int64)
    incumbent[:, 0] = np.arange(4)
    graphs = (tables, blocks.reshape(4, 324), np.full(4, 1000, np.int64), incumbent)
    result = repair(solve, graphs, 2, 100)
    assert [r["selected_units"] for r in result] == [1000, 1001, 1010, 1000]
    assert [r["refined"] for r in result] == [False, True, True, False]
    assert audit(graphs, result, 100)["replaced"] == [3]
    assert audit(graphs, repair(solve, graphs, 2, 0), 0)["replaced"] == [1, 2, 3]
    # The optimum is a valid new filter but does not prove that replacing
    # the admissible 1010 incumbent was necessary.
    fake = deepcopy(result)
    fake[2].update(labels=[0]*9, selected_units=1000, replaced=True)
    try:
        audit(graphs, fake, 100)
    except ValueError as exc:
        assert "missing witness" in str(exc)
    else:
        raise AssertionError("an unnecessary change passed verification")
    print("boundary: exact refinement and unnecessary replacement checked")


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        native = build(work)
        boundary(native)
        example(native)
