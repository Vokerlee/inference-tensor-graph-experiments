"""How many filter positions must move together to escape pair descent?"""

import ctypes
import json
from pathlib import Path
import sys

import numpy as np

from pbqp_certified_export import export
from pbqp_recombine import evaluate


def scan(tables, starts):
    """Exhaustive price and distance check, independent of residual pruning."""
    count = len(tables)
    result = np.empty((count, 10, 3), dtype=np.int64)
    if count:
        assert tables.shape == (count, 2997) and starts.shape == (count, 10)
        assert all(a.dtype == np.int64 and a.flags.c_contiguous for a in (tables, starts))
        np.testing.assert_array_equal(evaluate(tables, starts[:, 1:]), starts[:, 0])
        fn = ctypes.CDLL(str(Path("radius.so").resolve())).radii
        fn.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]
        fn.restype = ctypes.c_int
        if fn(tables.ctypes.data, starts.ctypes.data, result.ctypes.data, count):
            raise ValueError("radius scan rejected input")
    return result


def digits(word):
    return word // 9**np.arange(8, -1, -1) % 9


def cuts(table, start, end):
    """Induce a binary graph on a nearest strict improvement. Check all cuts."""
    sites = np.flatnonzero(start != end)
    size = len(sites)
    masks = np.arange(2**size)[:, None] >> np.arange(size) & 1
    plans = np.tile(start, (len(masks), 1))
    plans[:, sites] = np.where(masks, end[sites], start[sites])
    values = evaluate(table[None], plans)
    delta = values-values[0]
    single = 1 << np.arange(size)
    unary = delta[single]
    left, right = np.triu_indices(size, 1)
    pair = delta[single[left]+single[right]]-unary[left]-unary[right]
    np.testing.assert_array_equal(masks@unary+(masks[:, left]*masks[:, right])@pair, delta)
    assert delta[-1] < 0 and np.all(delta[:-1] >= 0)
    # Any bipartition must lose the gain when cross interactions are removed.
    cross = delta[-1]-delta[1:-1]-delta[-2:0:-1]
    direct = np.abs(masks[:, left]-masks[:, right])@pair
    np.testing.assert_array_equal(direct[1:-1], cross)
    assert cross.max() <= delta[-1]
    return dict(sites=sites.tolist(), unary=unary.tolist(), edges=pair.tolist(),
                gain=int(-delta[-1]), weakest_cut=int(-cross.max()))


class Cohort:
    def __init__(self):
        self.cases = []
        self.layers = 0

    def collect(self, tables, pair, exact, codes):
        """Keep only strict misses, before proceeding to the next fitted layer."""
        for i in np.flatnonzero(pair[:, 20] > exact[:, 20]):
            self.cases.append((self.layers, int(i), tables[i].copy(), pair[i, 20:30].copy(),
                               int(exact[i, 20]), codes[i].copy()))
        self.layers += 1

    def summarize(self):
        assert self.layers == 33
        tables = np.array([c[2] for c in self.cases])
        starts = np.array([c[3] for c in self.cases])
        results = scan(tables, starts)
        records, samples = [], {}
        histogram = [0]*10
        gains = np.zeros(10, dtype=np.int64)
        for case, values in zip(self.cases, results, strict=True):
            layer, channel, table, local, optimum, codes = case
            found = np.flatnonzero(values[:, 0])
            assert len(found) and found[0] >= 3 and values[:, 1].min() == optimum
            distance = int(found[0])
            histogram[distance] += 1
            targets = digits(values[found, 2, None])
            start = local[1:]
            np.testing.assert_array_equal((targets != start).sum(1), found)
            np.testing.assert_array_equal(evaluate(table[None], targets), values[found, 1])
            moved = (codes[np.arange(9), targets[0]] != codes[np.arange(9), start]).any(1)
            np.testing.assert_array_equal(moved, targets[0] != start)
            binary = cuts(table, start, targets[0])
            assert binary["gain"] == local[0]-values[distance, 1]
            gains += local[0]-np.minimum.accumulate(np.minimum(local[0], values[:, 1]))
            record = dict(layer=layer, channel=channel, pair=local.tolist(), exact=optimum,
                          radius=distance, nearest=targets[0].tolist(), graph=binary,
                          by_distance={int(d): values[d].tolist() for d in found})
            records.append(record)
            if distance not in samples or samples[distance]["gain"] < binary["gain"]:
                samples[distance] = dict(gain=binary["gain"], index=len(records)-1,
                                         tables=table.tolist())
        return dict(total=self.layers*64, histogram=histogram, recovered=gains.tolist(),
                    rows=records, samples=samples)


if __name__ == "__main__":
    root, dest, name = sys.argv[1:]
    cohort = Cohort()
    export(Path(root), Path(dest), name, observe=cohort.collect)
    report = cohort.summarize()
    audit = json.loads((Path(dest)/"audit.json").read_text())["summary"]
    assert sum(report["histogram"]) == audit["nonzero"]["vs_pairs"]
    report["audit"] = audit
    print(name, report["histogram"], report["recovered"])
    (Path(dest)/"radii.json").write_text(json.dumps(report, separators=(",", ":"))+"\n")
