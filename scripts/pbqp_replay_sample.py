"""Optionally rebuild and run the native solver on the two archived development sets."""

from contextlib import chdir
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def contrast(model, costs, packet, target, volume):
    """What does the nine-label example predict on the compact sample?"""
    import numpy as np
    from pbqp_gram import decode
    from pbqp_order_race import run

    metric, field = decode(costs, packet, "blocks")
    h = field.reshape(len(costs), 9, 8)
    indices = np.arange(9)
    blocks = metric.reshape(len(costs), 9, 8, 9, 8).transpose(0, 1, 3, 2, 4)
    local = blocks[:, indices, indices]
    slope = np.sum(h*h, axis=2)
    curvature = np.einsum("nik,nikl,nil->ni", h, local, h)
    score = np.where(slope > 0, np.inf, 0.0)
    np.divide(slope**2, curvature, out=score, where=curvature > 0)
    order = np.argsort(-score, axis=1, kind="stable")
    counts = run(costs, metric, field, order, target)
    shifted = run(costs, metric, field, np.roll(order, 1, axis=0), target)
    print(model, "nonpositive curvature on active vertices",
          np.count_nonzero((slope > 0) & (curvature <= 0)))
    for key, work in (("volume", np.asarray(volume)), ("field", counts),
                      ("shifted field", shifted)):
        print(model, key, work.sum(), work.max(), "wins/losses vs volume",
              np.count_nonzero(work < volume), np.count_nonzero(work > volume))
    print(model, "contrast counts", json.dumps(dict(
        field=counts.tolist(), shifted=shifted.tolist(), volume=volume)))


def replay(root):
    import numpy as np
    from pbqp_check_single import verify
    from pbqp_child_orders import collect, report
    from pbqp_order_race import library, record

    base = root/"reports/statistics/2026-12-28-pbqp-geometry"
    for model in ("taesd3", "taef1"):
        path = base/"compact"/model/"sample.npz"
        saved = json.loads((base/"races"/model/"race.json").read_bytes())
        orders = library()
        assert sha256(path.read_bytes()).hexdigest() == saved["sample"]
        assert orders.tolist() == saved["library"]
        with np.load(path, allow_pickle=False) as data:
            costs = np.ascontiguousarray(data["tables"])
            assert costs.shape == (33, 2997)
            fresh = record(costs, data["blocks"], data["target"], orders)
            contrast(model, costs, data["blocks"], data["target"], fresh["volume"])
        # record() requires exact assignments and costs. Floating-point
        # factorization can change the number of expanded prefixes.
        old = saved["records"][0]
        print(model, "33 graphs solved in 32 fixed orders, volume and shifted volume")
        for key in ("counts", "volume", "mismatched"):
            print(key, "changed work entries", np.count_nonzero(
                np.asarray(fresh[key]) != np.asarray(old[key])))
        print(model, "child oracle on the same 33 graphs")
        report(model, collect(model, base/"compact"))
        print(model, "archived CPU controls")
        with chdir(root):
            verify(model)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for this verification.")
    root = Path(__file__).resolve().parents[1]
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
    # The original kernel loader expects orders.so in the current directory.
    # Build and load only our own library in a fresh temporary directory.
    with TemporaryDirectory() as work:
        subprocess.run(["g++", "-std=c++20", "-O3", "-march=native",
                        "-ffp-contract=off", "-fopenmp", "-fPIC", "-shared",
                        str(root/"scripts/pbqp_child_orders.cpp"), "-o", "orders.so"],
                       cwd=work, check=True)
        with chdir(work):
            replay(root)


if __name__ == "__main__":
    main()
