"""An optimistic control: perfect child ordering within a fixed tree.

Use the actual solver and equality rule. Check the lower bound by a
second traversal starting with the original incumbent but exploring an
optimal path before all alternative children.
"""

import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from pbqp_gram import decode, triangular
from pbqp_order_race import library, volumes, ROOT
from pbqp_pivot import kernel


def count(table, metric, field, order, target):
    n = len(table)
    indices = np.arange(n)
    order = np.ascontiguousarray(order, dtype=np.int64)
    coords = (order[:, :, None]*8+np.arange(8)).reshape(n, -1)
    g = metric[indices[:, None, None], coords[:, :, None], coords[:, None, :]]
    h = field[indices[:, None], coords]
    guide, _ = triangular(table, g, h)
    out = np.empty((n, 31), np.int64)
    args = table, guide, order, out
    assert target.shape == (n, 31) and order.shape == (n, 9)
    assert all(x.dtype == np.int64 and x.flags.c_contiguous for x in (*args, target))
    if kernel()(*(x.ctypes.data for x in args), n, 4):
        raise ValueError("unmodified traversal failed")
    np.testing.assert_array_equal(out[:, :30], target[:, :30])
    lower = np.empty(n, np.int64)
    audit = ctypes.CDLL(str(Path("orders.so").resolve())).audit_siblings
    audit.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]
    audit.restype = ctypes.c_int
    if audit(*(x.ctypes.data for x in (table, guide, order, target, lower)), n):
        raise ValueError("oracle did not attain the mandatory count")
    assert np.all((0 < lower) & (lower <= out[:, 30]))
    assert np.all((lower == out[:, 30]) | (out[:, 10] > out[:, 20]))
    return out[:, 30], lower


def collect(name, directory=ROOT):
    path = directory/name/"sample.npz"
    with np.load(path, allow_pickle=False) as data:
        table = np.ascontiguousarray(data["tables"])
        target = np.ascontiguousarray(data["target"])
        metric, field = decode(table, data["blocks"], "blocks")
    assert table.shape == (33, 2997)
    volume = np.argsort(-volumes(metric), axis=1, kind="stable")
    orders = [np.broadcast_to(v, volume.shape) for v in library()]+[volume]
    work = np.array([count(table, metric, field, order, target) for order in orders])
    return dict(sample=sha256(path.read_bytes()).hexdigest(),
                improved=(target[:, 10] > target[:, 20]).tolist(),
                usual=work[:, 0].tolist(), minimum=work[:, 1].tolist())


def report(name, data):
    regular = np.array(data["usual"])
    core = np.array(data["minimum"])
    assert regular.shape == core.shape == (33, 33)
    print(name, "fewer using oracle", np.sum(core < regular), "of", core.size)
    for title, a, b in (("physical", regular[0], core[0]), ("volume", regular[-1], core[-1]),
                        ("best rule per graph", regular[:-1].min(0), core[:-1].min(0)),
                        ("all fixed orders", regular[:-1], core[:-1])):
        print(title, a.sum(), b.sum(), "mandatory share", round(b.sum()/a.sum(), 6))
    print("best fixed order with perfect children", core[:-1].sum(1).min())
    print("volume beats perfect children on physical", (regular[-1] < core[0]).sum())


if __name__ == "__main__":
    data = {}
    for model in ("taesd3", "taef1"):
        data[model] = collect(model)
        report(model, data[model])
    Path(sys.argv[1]).write_text(json.dumps(data, separators=(",", ":"))+"\n")
