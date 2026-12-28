"""Compile hidden-profile guarantees into deterministic kernel dispatch tables."""

from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from layout_budgets import game
from layout_hidden import combine
from layout_table import Dispatcher, HEADER, INDEX, OFFSET, TRANSITION


def compile_table(layers, terminal, start, h):
    n, size = len(layers), len(layers[0][0])
    rows = [{} for _ in layers]
    roots = []
    counts = {}

    def emit(source, choices, worst, value):
        # Tighten each offered budget to one attainable Pareto point.
        # This forgets unused credit and still guarantees both inequalities.
        def choose(points, x, y):
            return min(((a, b) for a, b in points if a <= x and b <= y),
                       key=lambda t: (max(t), sum(t), t))

        @cache
        def row(i, p, u, pending, budget):
            if i == n:
                return 0
            x, y = budget
            result = []
            for token in range(size if i+h < n else 1):
                visible = pending+(token,) if i+h < n else pending
                candidates = []
                for a, b, q, k, v, points in choices(i, p, u, visible):
                    for left, right in points:
                        if a+left <= x and b+right <= y:
                            rank = max(a+left, b+right), a+b+left+right, k, left, right
                            candidates.append((rank, k, q, v, (left, right)))
                _, kernel, q, v, child = min(candidates, key=lambda t: t[0])
                link = row(i+1, q, v, visible[1:], child)
                result.append((kernel, link))
            return rows[i].setdefault(tuple(result), len(rows[i]))

        # Unlike subsequent decisions, the initial h masks are consumed
        # without an output. Budget tightening can use that information.
        for prefix in product(range(size), repeat=h):
            root = choose(worst(0, start, source, prefix), value, value)
            roots.append(row(0, start, source, prefix, root))
        counts["visited"] = row.cache_info().currsize
        row.cache_clear()

    result = game(layers, terminal, start, h, emit=emit)
    blob = bytearray(HEADER.pack(n, h, size))
    data = bytearray(b"".join(INDEX.pack(r) for r in roots))
    for stage in rows:
        blob += OFFSET.pack(HEADER.size+OFFSET.size*(n+1)+len(data))
        for index, transitions in enumerate(stage):
            assert stage[transitions] == index
            for kernel, child in transitions:
                data += TRANSITION.pack(kernel, child)
    blob += OFFSET.pack(HEADER.size+OFFSET.size*(n+1)+len(data))
    blob += data
    counts.update(h=h, rows=list(map(len, rows)), guarantee=result["value"],
                  digest=sha256(blob).hexdigest(), bytes=len(blob), words=size**n)
    return bytes(blob), counts


def verify(dispatch, layers, terminal, start):
    """Longest difference path vs any legal rival, outside the budget recursion."""
    n, h, size = dispatch.n, dispatch.h, dispatch.size
    assert n == len(layers) and size == len(layers[0][0])
    worst = []
    for profile in (0, 1):
        active = {}
        for j, prefix in enumerate(product(range(size), repeat=h)):
            active[dispatch.first(j), prefix, start, start] = (0, prefix)
        for i, stage in enumerate(layers):
            updated = {}
            for (r, pending, p, q), (excess, word) in active.items():
                for m in range(size if i+h < n else 1):
                    extra = (m,) if i+h < n else ()
                    letter, *rest = pending+extra
                    kernel, link = dispatch.transition(i, r, m)
                    chosen, = [e for e in stage[p][letter] if e[3] == kernel]
                    for alternative in stage[q][letter]:
                        state = link, tuple(rest), chosen[2], alternative[2]
                        score = excess+chosen[profile]-alternative[profile], word+extra
                        if state not in updated or score > updated[state]:
                            updated[state] = score
            active = updated
        value, witness = max((x+terminal[p][profile]-terminal[q][profile], word)
                             for (_, _, p, q), (x, word) in active.items())
        dispatch.reset()
        route = []
        for j, m in enumerate(witness):
            route.extend(dispatch.feed(m))
            assert len(route) == (n if j+1 == n else max(0, j+1-h))
        # Replay the tight word through feed rather than the stage API.
        p, paid, rival = start, 0, {start: 0}
        for stage, m, k in zip(layers, witness, route, strict=True):
            action, = [e for e in stage[p][m] if e[3] == k]
            p, paid = action[2], paid+action[profile]
            next_price = {}
            for q, x in rival.items():
                for edge in stage[q][m]:
                    cost = x+edge[profile]
                    f = edge[2]
                    next_price[f] = min(next_price.get(f, cost), cost)
            rival = next_price
        optimum = min(x+terminal[q][profile] for q, x in rival.items())
        assert paid+terminal[p][profile]-optimum == value
        worst.append(dict(excess=value, word=witness, kernels=route))
    return worst


def main():
    directory = Path("reports/statistics")
    source = directory/"2026-12-28-layout-lookahead"/"replay"
    proof = directory/"2026-12-28-layout-dispatch"/"hidden"/"hidden.json"
    baseline = json.loads(proof.read_bytes())["profiles"]
    destination = Path("dispatch")
    destination.mkdir(exist_ok=True)
    summary = {}
    for model in ("mobile", "axis"):
        for workers in (1, 2):
            stem = f"{model}-{workers}"
            records = [json.loads((source/f"{stem}-{k}.json").read_bytes()) for k in (0, 1)]
            args = combine(model, records, True)
            ref = baseline[stem+"-kernel"]
            for h, row in enumerate(ref["horizons"]):
                key = f"{stem}-h{h}"
                blob, stats = compile_table(*args, h)
                stats["worst"] = verify(Dispatcher(blob), *args)
                assert stats["guarantee"] == row["value"] == max(t["excess"] for t in stats["worst"])
                print(key, stats["guarantee"], stats["visited"], stats["rows"], len(blob), flush=True)
                (destination/(key+".bin")).write_bytes(blob)
                summary[key] = stats
            assert row["value"] == ref["full_lower"]
    (destination/"controllers.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
