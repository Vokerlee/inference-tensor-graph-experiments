"""Try to keep packet histories separate until a short preview resolves them.

A rank is one packet history for a particular request prefix. To keep sender
lookahead at three, all ranks joined by observations of two future requests
must have a common predecessor. Earlier merges can join such components.
Prefer packings with small components, auditing successful tables separately.
"""

from collections import Counter
import json
from pathlib import Path
import random
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_bounded import Bounded, compile_node, groups
from layout_joint_check import audit
from layout_joint_table import Decoder, audit as serialized, compile_decoder
from layout_lookahead import transitions
from layout_regrouped import Incompatible
from layout_sender import flatten, read_times


def cluster(row, below, width, h, mode):
    seed, style = mode
    rng = random.Random(seed)
    tasks = list(groups(row, below, h))
    rng.shuffle(tasks)
    letters = list(range(len(row)))
    rng.shuffle(letters)

    def key(item):
        m, mask, group = item
        (_, pool), classes = below[row[m][0]]
        _, f, r, _ = group[0]
        block = classes[1][flatten((f, r), pool)]
        return letters[m], block, -len(group)

    if style < 4:
        tasks.sort(key=key)
    elif style < 6:
        tasks.sort(key=lambda t: -len(t[2]))
    elif style < 8:
        tasks.sort(key=lambda t: (letters[t[0]], -len(t[2])))
    bins = [[], []]
    for m, mask, group in tasks:
        if len(group) > width:
            raise Incompatible("oversized group")
        choices = []
        for p in (0, 1):
            if mask & (1 << p):
                for i, current in enumerate(bins[p]):
                    if len(current)+len(group) > width:
                        continue
                    shared = any(s == m for s, *_ in current)
                    if style <= 1 and not shared:
                        continue
                    cell = (not shared if style%2 else False, -len(current), rng.random())
                    choices.append((cell, p, i))
        if choices:
            _, p, i = min(choices)
        else:
            p = rng.choice([f for f in (0, 1) if mask & (1 << f)])
            i = len(bins[p])
            bins[p].append([])
        for _, f, r, kernels in group:
            bins[p][i].append((m, (f, r), kernels[p, f]))
    if style <= 1:
        for cells in bins:
            cells.sort(key=len, reverse=True)
            while len(cells) >= 2:
                target = next((i for i in range(len(cells)-1)
                               if len(cells[i])+len(cells[-1]) <= width), None)
                if target is None:
                    break
                cells[target].extend(cells.pop())
                cells.sort(key=len, reverse=True)
    return bins


def score(node, penalty):
    (_, pool), classes = node
    sizes = [sorted(Counter(c).values(), reverse=True) for c in classes[1:]]
    # Charge each ordered pair joined by two future observations.
    joined = sum(k*(k-1) for k in sizes[1])
    return (10*sum(pool)+penalty*joined, sizes[1][0], sizes[0][0], sum(pool))


class Clustered(Bounded):
    def __init__(self, base, packets, seed, penalty):
        self.base, self.packets = base, tuple(packets)
        self.rows = [{} for _ in packets]
        below = {}
        rng = random.Random(seed)
        for u, demand in sorted(base.needs[-1].items()):
            f = 1 if demand.right else 0
            below[u] = ((u, (1-f, f)), [(0,)]*3)
        for i in reversed(range(len(packets))):
            current = {}
            cache = {}
            for u, row in sorted(base.steps[i].items()):
                key = tuple((below[v][0][1], tuple(below[v][1]), parents)
                            for v, parents, _ in row)
                if key not in cache:
                    best = None
                    for trial in range(20):
                        mode = rng.randrange(2**30), trial%10
                        try:
                            node, _ = compile_node(u, row, below, packets[i], 3, mode, cluster)
                        except Incompatible as exc:
                            raise Incompatible(f"depth {i}: {exc}") from exc
                        rating = score(node, penalty)
                        if best is None or rating < best[0]:
                            best = (rating, mode)
                    cache[key] = best[1]
                current[u], out = compile_node(u, row, below, packets[i], 3, cache[key], cluster)
                self.rows[i][current[u][0]] = out
            below = current
        self.root, _ = below[base.root]
        self.count = sum(self.root[1])
        self.required = sum(len(links) for _, links in self.rows[0][self.root])
        if self.count > 1:
            raise Incompatible(f"initial alphabet needs {self.required} symbols")


def search(tables, packet):
    base = Advice(tables[:3])
    for attempt, penalty in enumerate((0, 1)):
        try:
            code = Clustered(base, packet, attempt, penalty)
        except Incompatible:
            continue
        assert audit(tables[:3], code)["words"] == 2**36
        hist = read_times(code)
        end = {i: max(j for j, v in enumerate(row) if v) for i, row in hist.items()}
        assert max(d-int(i) for i, d in end.items()) == 3
        payload, _ = compile_decoder(code)
        assert serialized(tables, Decoder(payload)) == 2**36
        print("verified", code.required, penalty, attempt, len(payload), flush=True)
        return dict(widths=packet, horizon=3, penalty=penalty, seed=attempt, deadlines=end,
                    bytes=len(payload), used=code.required, histograms=hist)
    raise Incompatible("no certificate found for these two packings")


if __name__ == "__main__":
    report = {}
    records = REPLAY.parent.parent / "2026-12-28-layout-dispatch/advice"
    plans = json.loads((records/"joint.json").read_bytes())
    for name in ("axis-2-0", "axis-2-1"):
        data = json.loads((REPLAY/(name+".json")).read_bytes())
        tables = transitions("axis", data["rows"], data["final_ns"])
        row = next(x for x in plans[name]["frontier"] if x["extra"] == 1)
        report[name] = {"37": search(tables, row["widths"])}
    if len(sys.argv) > 1:
        assert json.loads(json.dumps(report)) == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("clusters.json").write_text(json.dumps(report, indent=2)+"\n")
