"""Distinguish endpoint distance from the cost of escaping by one-site moves."""

import hashlib
from heapq import heappop, heappush
import json
from pathlib import Path
import sys

import numpy as np

from pbqp_census import PAIRS, score

WIDTH = 9
SITES = 9
BUDGET = 64
MAX_STATES = 350_000


class Row:
    def __init__(self, data):
        self.data = data
        self.linear = data[:81].reshape(SITES, WIDTH)
        self.links = np.zeros((SITES, WIDTH, SITES, WIDTH), dtype=np.int64)
        for (i, j), matrix in zip(PAIRS, data[81:].reshape(-1, WIDTH, WIDTH), strict=True):
            self.links[i, :, j] = matrix
            self.links[j, :, i] = matrix.T
        self.index = np.arange(SITES)

    def changes(self, x):
        """For each possible replacement, compute the exact change in cost."""
        fields = self.linear + self.links[self.index, x].sum(0)
        return fields - fields[self.index, x, None]

    def descend(self, start, frozen=None):
        """Temporarily hold a forced position until the others settle."""
        x = list(start)
        fields = self.linear + self.links[self.index, x].sum(0)
        updates = 0
        while True:
            changed = False
            for i in range(SITES):
                if i == frozen:
                    continue
                a = int(fields[i].argmin())
                if fields[i, a] < fields[i, x[i]]:
                    fields += self.links[i, a] - self.links[i, x[i]]
                    x[i] = a
                    changed = True
                    updates += 1
            if not changed:
                if frozen is None:
                    return score(self.data, x), x, updates
                frozen = None


def restarts(row, start):
    rng = np.random.default_rng(59123)
    best = score(row.data, start)
    forced, random = [], []
    for i, current in enumerate(start):
        for a in range(WIDTH):
            if a != current:
                x = list(start)
                x[i] = a
                forced.append(row.descend(x, frozen=i))
                random.append(row.descend(rng.integers(WIDTH, size=SITES).tolist()))

    def result(trials):
        value, x, _ = min(trials)
        return dict(cost=min(best, value), improvement_count=sum(t[0] < best for t in trials),
                    updates=sum(t[2] for t in trials), labels=x if value < best else start)
    return dict(forced=result(forced), random=result(random))


def flood(row, start, budget):
    """Expand the cheapest exposed vertex. Stop on discovering a better one.

    Before each expansion every edge leaving the explored region ends
    in the heap. To reach a better assignment any path has to cross
    that boundary. The largest boundary minimum encountered is therefore
    a lower bound on the peak of any such path. The parent path gives
    a matching upper bound when a better endpoint is found.
    """
    start = tuple(start)
    initial = score(row.data, start)
    parents = {start: None}
    queue = [(initial, start)]
    peak = initial
    for step in range(1, budget+1):
        if not queue or len(parents) + 72 > MAX_STATES:
            break
        value, x = heappop(queue)
        assert score(row.data, x) == value >= initial
        peak = max(peak, value)
        deltas = row.changes(x).tolist()
        for i in range(SITES):
            for a in range(WIDTH):
                if a == x[i]:
                    continue
                y = x[:i] + (a,) + x[i+1:]
                if y in parents:
                    continue
                parents[y] = x
                cost = value + deltas[i][a]
                if cost < initial:
                    route = []
                    node = y
                    while node is not None:
                        route.append(dict(labels=node, cost=score(row.data, node)))
                        node = parents[node]
                    route.reverse()
                    assert route[-1]["cost"] == cost
                    assert max(r["cost"] for r in route) == peak
                    for p, q in zip(route, route[1:]):
                        assert sum(a != b for a, b in zip(p["labels"], q["labels"])) == 1
                    return dict(cost=cost, expanded=step, seen=len(parents),
                                barrier=peak-initial, route=route)
                heappush(queue, (cost, y))
    return dict(cost=initial, expanded=len(parents)-len(queue),
                seen=len(parents), lower_bound=peak-initial)


def archive(root):
    for model in ("taesd3", "taef1"):
        saved = root / "2026-12-27-pbqp-distance" / model / "distances.json"
        records = json.loads(saved.read_text())
        for group, name, keys in [("rotations", "probes", ("intact", "descent", "exact")),
                                  ("squares", "sample", ("records",))]:
            with np.load(root / ("2026-12-27-pbqp-"+group) / model / (name+".npz")) as batch:
                for key in keys:
                    for raw in batch[key]:
                        data = np.ascontiguousarray(raw[:2997], dtype=np.int64)
                        assert np.abs(data).max() < 10**14
                        digest = hashlib.sha256(data.tobytes()).hexdigest()
                        yield digest, Row(data), records[digest]


def main(root, dest):
    dest.mkdir(exist_ok=True)
    records = {}
    for digest, row, prior in archive(root):
        if digest in records:
            continue
        x = prior["before"]
        assert score(row.data, x) == prior["pair"]
        # These three controls see only the original table and pair solution.
        result = restarts(row, x)
        result["frontier"] = flood(row, x, BUDGET)
        result["pair"] = prior["pair"]
        result["optimum"] = prior["optimum"]
        for key in ("forced", "random", "frontier"):
            assert prior["optimum"] <= result[key]["cost"] <= prior["pair"]
        # Only the diagnostic gets a larger budget, only on known misses.
        if prior["pair"] > prior["optimum"]:
            result["diagnostic"] = flood(row, x, MAX_STATES)
            result["distance"] = len(prior["witness"]["changes"])
        records[digest] = result
    assert len(records) == 226
    (dest/"escape.json").write_text(json.dumps(records, allow_nan=False)+"\n")
    for mode in ("forced", "random", "frontier"):
        print(mode, sum(r[mode]["cost"] == r["optimum"] for r in records.values()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
