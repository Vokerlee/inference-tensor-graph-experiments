"""Optionally rebuild and run the native solver on the two archived development sets."""

from contextlib import chdir
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def replay(root):
    import numpy as np
    from pbqp_check_single import verify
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
        # record() requires exact assignments and costs. Floating-point
        # factorization can change the number of expanded prefixes.
        old = saved["records"][0]
        print(model, "33 graphs solved in 32 fixed orders, volume and shifted volume")
        for key in ("counts", "volume", "mismatched"):
            print(key, "changed work entries", np.count_nonzero(
                np.asarray(fresh[key]) != np.asarray(old[key])))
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
                        str(root/"scripts/pbqp_pivot.cpp"), "-o", "orders.so"],
                       cwd=work, check=True)
        with chdir(work):
            replay(root)


if __name__ == "__main__":
    main()
