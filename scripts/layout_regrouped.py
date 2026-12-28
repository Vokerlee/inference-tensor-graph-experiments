"""Compile packet values by grouping continuations with a shared observation.

A successful packing is a sufficient certificate. Failure of the restricted
construction is not evidence that no bounded-preview encoder exists.
"""

from collections import defaultdict
import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_joint_check import audit
from layout_joint_stream import JointStream
from layout_joint_table import compile_decoder, Decoder, audit as audit_serialized
from layout_lookahead import transitions
from layout_sender import flatten, read_times


class Incompatible(Exception):
    """The selected rank counts or packing order prevented a merge."""


def components(size, links):
    """Connected components of pairs of ranks with a common continuation."""
    labels = list(range(size))

    def root(i):
        while labels[i] != i:
            labels[i] = labels[labels[i]]
            i = labels[i]
        return i

    for group in links:
        head = root(group[0])
        for member in group[1:]:
            labels[root(member)] = head
    return tuple(root(i) for i in range(size))


def pack(groups, bins, width, mode):
    """Combine indivisible tasks into parent ranks of equal capacity."""
    remaining = [width]*bins
    order = list(groups)
    if mode in (0, 1):
        order.sort(key=lambda i: -len(groups[i]))
    if mode in (4, 5):
        order.reverse()
    for key in order:
        records = groups[key]
        options = [i for i, size in enumerate(remaining) if size >= len(records)]
        if not options:
            raise Incompatible("capacity")
        j = min(options, key=remaining.__getitem__) if mode % 2 else options[0]
        for record in records:
            yield j, width-remaining[j], record
            remaining[j] -= 1
    assert all(v < width for v in remaining)


def rewrite(node, row, levels, width, horizon, mode):
    # A common continuation of horizon-1 letters in a child, preceded
    # by its request, must identify a single parent rank.
    buckets = defaultdict(list)
    for symbol, (child, links) in enumerate(row):
        comp = levels[child][horizon-1]
        for (p, _, _), dst, kernel in links:
            index = flatten(dst, child[1])
            buckets[symbol, comp[index]].append((p, index, dst, kernel))
    out = [(child, []) for child, _ in row]
    mapping = [[None]*sum(child[1]) for child, _ in row]
    by_layout = [{}, {}]
    for key, group in buckets.items():
        p = group[0][0]
        if any(other != p for other, *_ in group):
            raise Incompatible("layout")
        by_layout[p][key] = [(key[0], *item[1:]) for item in group]
    for p, count in enumerate(node[1]):
        for j, value, (m, index, dst, kernel) in pack(by_layout[p], count, 1 << width, mode):
            out[m][1].append(((p, j, value), dst, kernel))
            mapping[m][index] = flatten((p, j), node[1])

    # At zero observation all source ranks correspond to the same prefix.
    relations = [(0,)*sum(node[1])]
    for k in range(1, horizon):
        edges = defaultdict(list)
        for symbol, (child, _) in enumerate(row):
            comp = levels[child][k-1]
            for i, rank in enumerate(mapping[symbol]):
                edges[symbol, comp[i]].append(rank)
        relations.append(components(sum(node[1]), edges.values()))
    return out, relations


class Regrouped(JointStream):
    def __init__(self, base, packets, horizon, mode):
        super().__init__(base, packets)
        states = {self.root}
        self.rows = []
        for i in range(len(packets)):
            layer = {node: super(Regrouped, self).children(i, node) for node in sorted(states)}
            self.rows.append(layer)
            states = {child for row in layer.values() for child, _ in row}
        below = {node: [(0,)]*horizon for node in states}
        for i in reversed(range(len(packets))):
            current = {}
            for node, row in self.rows[i].items():
                try:
                    self.rows[i][node], current[node] = rewrite(
                        node, row, below, packets[i], horizon, mode)
                except Incompatible as exc:
                    raise Incompatible(f"{i}/{exc}") from exc
            below = current

    def children(self, depth, node):
        return self.rows[depth][node]


def test(tables, packets):
    base = Advice(tables[:3])
    for h in range(3, 12):
        failed = []
        for mode in range(6):
            try:
                code = Regrouped(base, packets, h, mode)
            except Incompatible as exc:
                failed.append(str(exc))
                continue
            assert audit(tables[:3], code)["words"] == 2**36
            hist = read_times(code)
            end = {i: max(j for j, v in enumerate(row) if v) for i, row in hist.items()}
            assert max(d-int(i) for i, d in end.items()) <= h
            payload, _ = compile_decoder(code)
            assert audit_serialized(tables, Decoder(payload)) == 2**36
            print("found", h, mode, end, len(payload), flush=True)
            return dict(widths=packets, horizon=h, strategy=mode, deadlines=end,
                        histograms=hist, bytes=len(payload))
        print("rejected", h, failed, flush=True)
    raise AssertionError("no packing found")


def main():
    report = {}
    records = REPLAY.parent.parent / "2026-12-28-layout-dispatch/advice"
    plans = json.loads((records/"joint.json").read_bytes())
    for name in ("axis-2-0", "axis-2-1"):
        data = json.loads((REPLAY/(name+".json")).read_bytes())
        tables = transitions("axis", data["rows"], data["final_ns"])
        row = next(x for x in plans[name]["frontier"] if x["extra"] == 1)
        print(name, flush=True)
        report[name] = test(tables, row["widths"])
    if len(sys.argv) > 1:
        assert report == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("regrouped.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
