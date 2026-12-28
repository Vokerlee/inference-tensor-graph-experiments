"""Race extra orders while retaining exactly the baseline PBQP vertex order."""

import ctypes
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import median
import sys

import numpy as np

from pbqp_native_race import trial
from pbqp_order_race import ROOT, library
from pbqp_pivot import kernel

WARMUP = 2
ROUNDS = 21


def choose(record, count):
    """Minimize first-proof expansions in hindsight, with a volume lane."""
    volume, costs = record["volume"], record["counts"]

    def key(group):
        return sum(min(values) for values in zip(volume, *(costs[i] for i in group), strict=True))

    choice = min(combinations(range(len(costs)), count), key=key)
    return choice, key(choice)


def schedule(name, tables, packet, expected, fixed, groups, race):
    """Compare the same 33 graphs as one batch and as separate requests."""
    split = name == "separate"
    width = 1 if split else len(tables)
    normal = kernel()
    rng = random.Random(773201)
    trials = []
    for rep in range(-WARMUP, ROUNDS):
        methods = list(groups)
        rng.shuffle(methods)
        row = {}
        # The same sequence for all methods, shuffled across rounds.
        ids = list(range(len(tables)))
        rng.shuffle(ids)
        graph, residual = np.ascontiguousarray(tables[ids]), packet[ids]
        for method in methods:
            backup = groups[method]["orders"]
            spec = ("volume", *backup) if backup else "volume"
            workers = 1 if split and not backup else 4
            results = []
            for begin in range(0, len(tables), width):
                end = begin + width
                answer, stats = trial(graph[begin:end], residual[begin:end], spec,
                                      fixed, workers, normal, race)
                np.testing.assert_array_equal(answer[:, :30], expected[ids[begin:end], :30])
                results.append(stats)
            row[method] = {key: sum(item[key] for item in results) for key in results[0]}
        if rep >= 0:
            trials.append(row)
    summary = {}
    for key in groups:
        record = {field: median(row[key][field] for row in trials) for field in trials[0][key]}
        for field in ("solve", "full"):
            ratios = [row[key][field]/row["volume"][field] for row in trials]
            record[field+"_ratios"] = [min(ratios), median(ratios), max(ratios)]
            record[field+"_wins"] = sum(x < 1 for x in ratios)
        summary[key] = record
        print(name, key, record)
    return dict(summary=summary, trials=trials)


def main(name):
    path = ROOT/name/"sample.npz"
    old = json.loads((ROOT.parent/"races"/name/"race.json").read_bytes())
    assert old["sample"] == sha256(path.read_bytes()).hexdigest()
    fixed = library()
    assert fixed.tolist() == old["library"]
    record, = old["records"]
    with np.load(path, allow_pickle=False) as data:
        tables = np.ascontiguousarray(data["tables"])
        packet, expected = data["blocks"], data["target"]
    assert len(tables) == len(record["volume"]) == 33
    race = ctypes.CDLL(str(Path("orders.so").resolve())).race_pivot
    race.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
    race.restype = ctypes.c_int
    groups = {}
    for k, key in enumerate(("volume", "pair", "triple", "quartet")):
        choice, ideal = choose(record, k)
        groups[key] = dict(orders=list(choice), ideal=ideal)
    result = dict(name=name, sample=old["sample"], warmup=WARMUP, rounds=ROUNDS,
                  groups=groups)
    for mode in ("batch", "separate"):
        result[mode] = schedule(mode, tables, packet, expected, fixed, groups, race)
    Path("matched.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1])
