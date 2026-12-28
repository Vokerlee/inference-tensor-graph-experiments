"""Bound sender delay while allowing more than the minimum rank count.

Each rank at a request prefix represents a partial packet stream, with
a fixed optimal prefix layout. Group ranks whose possible continuations
cannot be distinguished in time. Keep only tight predecessor edges.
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
from layout_regrouped import components, Incompatible
from layout_sender import flatten, read_times


def groups(row, below, h):
    """Each indivisible group must use one predecessor and one parent rank."""
    tasks = defaultdict(list)
    for symbol, (v, parents, kernels) in enumerate(row):
        child, classes = below[v]
        for f, size in enumerate(child[1]):
            for rank in range(size):
                index = flatten((f, rank), child[1])
                tasks[symbol, classes[h-1][index]].append((parents[f], f, rank, kernels))
    for (symbol, _), group in tasks.items():
        feasible = 3
        for parent, *_ in group:
            feasible &= parent
        if not feasible:
            raise Incompatible("different predecessors")
        yield symbol, feasible, group


def allocate(row, below, width, h, mode):
    tasks = list(groups(row, below, h))
    # Decreasing size, request then size, or stable request order.
    if mode == 0:
        tasks.sort(key=lambda t: -len(t[2]))
    if mode == 1:
        tasks.sort(key=lambda t: (t[0], -len(t[2])))
    bins = [[], []]
    for m, feasible, group in tasks:
        if len(group) > width:
            raise Incompatible("group exceeds packet capacity")
        choices = []
        for p in (0, 1):
            if feasible & (1 << p):
                for i, current in enumerate(bins[p]):
                    if len(current)+len(group) <= width:
                        shared = any(s == m for s, *_ in current)
                        priority = mode != 1 and not shared
                        load = -len(current)
                        choices.append((priority, load, p, i))
        if choices:
            _, _, p, i = min(choices)
        else:
            p = 0 if feasible & 1 else 1
            i = len(bins[p])
            bins[p].append([])
        for _, f, r, kernels in group:
            bins[p][i].append((m, (f, r), kernels[p, f]))
    return bins


def compile_node(u, row, below, width, h, mode, allocator=allocate):
    bins = allocator(row, below, 1 << width, h, mode)
    pool = tuple(map(len, bins))
    output = [(below[v][0], []) for v, _, _ in row]
    edges = [defaultdict(list) for _ in range(h)]
    for p in (0, 1):
        for j, items in enumerate(bins[p]):
            slot = flatten((p, j), pool)
            for packet, (m, dst, kernel) in enumerate(items):
                child, links = output[m]
                links.append(((p, j, packet), dst, kernel))
                index = flatten(dst, child[1])
                classes = below[child[0]][1]
                for k in range(1, h):
                    edges[k][m, classes[k-1][index]].append(slot)
    cls = [(0,)*sum(pool)] + [components(sum(pool), e.values()) for e in edges[1:]]
    return ((u, pool), cls), output


class Bounded(JointStream):
    """Retain the packet interface but choose the intermediate ranks afresh."""

    def __init__(self, base, packets, h, mode):
        self.base, self.packets = base, tuple(packets)
        self.rows = [{} for _ in packets]
        below = {}
        for u, demand in base.needs[-1].items():
            f = 1 if demand.right else 0
            below[u] = ((u, (1-f, f)), [(0,)]*h)
        for i in reversed(range(len(packets))):
            current = {}
            for u, row in base.steps[i].items():
                try:
                    current[u], out = compile_node(u, row, below, packets[i], h, mode)
                except Incompatible as exc:
                    raise Incompatible(f"{i}/{exc}") from exc
                self.rows[i][current[u][0]] = out
            below = current
        self.root, _ = below[base.root]
        self.count = sum(self.root[1])
        self.required = sum(len(links) for _, links in self.rows[0][self.root])
        if self.count > 1:
            raise Incompatible(f"first alphabet {self.required}")

    def children(self, depth, node):
        return self.rows[depth][node]


def test(tables, packets):
    base = Advice(tables[:3])
    for h in range(3, 12):
        failed = []
        for mode in range(3):
            try:
                code = Bounded(base, packets, h, mode)
            except Incompatible as exc:
                failed.append(str(exc))
                continue
            assert audit(tables[:3], code)["words"] == 2**36
            hist = read_times(code)
            end = {i: max(j for j, v in enumerate(row) if v) for i, row in hist.items()}
            assert max(d-int(i) for i, d in end.items()) <= h
            payload, _ = compile_decoder(code)
            assert audit_serialized(tables, Decoder(payload)) == 2**36
            print("found", h, mode, code.required, end, len(payload), flush=True)
            return dict(widths=packets, horizon=h, strategy=mode, deadlines=end,
                        histograms=hist, bytes=len(payload), used=code.required)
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
        original = row["widths"]
        # Preserve the initial packet. The 38th bit is sent at the end.
        longer = [original[0]] + [max(0, min(3, 38-original[0]-3*i)) for i in range(11)]
        report[name] = {"37": test(tables, original), "38": test(tables, longer)}
        assert [x["horizon"] for x in report[name].values()] == [4, 3]
    if len(sys.argv) > 1:
        assert report == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("bounded.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
