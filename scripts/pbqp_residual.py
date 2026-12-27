"""Audit residual work and explicit storage after exact conditional tests."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from pbqp_frontier import site_model


def describe(rows):
    live = [(size, words, n) for size, words, n in rows if size]
    counts = [sum(n == i for _, _, n in live) for i in range(5)]
    # An explicit packed representation, without table sharing. Each live
    # problem starts with four lengths, the target bucket and a base offset.
    packed = sum(6 + words for _, words, _ in live)
    states = sum(size for size, _, _ in live)
    return dict(total=len(rows), live=len(live), dropped=len(rows)-len(live),
                free=counts, states=states, max_states=max(x[0] for x in live),
                packed_bytes=8*packed, blocks128=sum((x[0]+127)//128 for x in live),
                heavy_states=sum(size for size, _, n in live if n > 2))


def profile(program, record):
    q = site_model(record)
    text = " ".join(map(str, q[np.triu_indices(30)].tolist()))
    data = subprocess.check_output([program], input=text, text=True, timeout=120)
    rows = [list(map(int, line.split())) for line in data.splitlines()]
    result = {}
    for flag, name in enumerate(("unrefined", "descent")):
        subset = [row for row in rows if row[1] == flag]
        assert set(row[0] for row in subset) == set(range(382))
        result[name] = dict(unary=describe([r[2:5] for r in subset]),
                            star=describe([r[5:8] for r in subset]),
                            max_passes=max(row[-1] for row in subset))
    result["counts"] = rows
    return result


def main(program, source, out):
    out.mkdir(exist_ok=True)
    for name in ("taesd", "taesdxl"):
        result = profile(program, json.loads((source / f"{name}.json").read_text()))
        (out / f"{name}-residual.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
