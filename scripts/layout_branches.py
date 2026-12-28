"""Choose legal next precision requests after each observed mask prefix.

A language is shared across input layouts and all price histories. The
executor sees the current price table. The controller need only remember
a node of a finite acyclic graph to know its next legal requests.
"""

from functools import cache
import json
from pathlib import Path
import sys

from layout_advice_test import ROOT
from layout_alphabets import panel
from layout_lookahead import transitions
from layout_switching import lift, pool
from layout_synthesis import evaluate


def profiles():
    base = {name: transitions(k, raw["rows"], raw["final_ns"])[:3]
            for name, k, raw in panel() if k == "axis"}
    records = json.loads((ROOT/"immediate"/"replay.json").read_bytes())["records"]
    extra = {}
    for name, row in records.items():
        if "prices" in row:
            p = row["prices"]
            extra[name] = transitions("axis", p["rows"], p["final_ns"])[:3]
    assert len(base) == 16 and len(extra) == 4
    return base, extra


def keep_best(rows, key, value, links):
    previous = rows.get(key)
    if previous is None or value > previous[0]:
        rows[key] = value, links


def pareto(rows):
    """More words, a narrower price interval and more safe entries suffice."""
    keep = {}
    for key in sorted(rows, key=lambda x: (-rows[x][0], x[1]-x[0], -x[2].bit_count())):
        a, b, good = key
        if not any(x >= a and y <= b and flags & good == good for x, y, flags in keep):
            keep[key] = rows[key]
    return keep


def unite(a, b):
    return min(a[0], b[0]), max(a[1], b[1]), a[2] & b[2]


def solve(game, width, rescue, prune=True):
    """Maximize support. A mandatory constant word must remain legal to the end."""
    layers, final, start = game
    profiles, remainder = divmod(len(layers[0][0]), width)
    assert profiles and not remainder
    menus = [lift([m], profiles) if width == 8 else (m,) for m in range(width)]
    assert width == 8 or profiles == 1
    maps = [evaluate(table) for table in layers]
    widths = [0]*len(layers)
    delta = final[1]-final[0]

    @cache
    def visit(i, mandatory):
        if i == len(layers):
            return {(delta, delta, 3): (1, ())}
        partial = {}
        optional = True
        for m, letters in enumerate(menus):
            force = m in mandatory or (rescue and m == 0)
            need = (m,) if m in mandatory else ()
            branch = {}
            for child, (count, _) in visit(i+1, need).items():
                record = maps[i](child, letters)
                if record[2]:
                    keep_best(branch, record, count, ((m, need, child),))
            # The empty language is represented separately by optional.
            merged = {} if force else dict(partial)
            if optional:
                for key, (count, link) in branch.items():
                    keep_best(merged, key, count, link)
            for prev, (count, links) in partial.items():
                for key, (size, link) in branch.items():
                    parent = unite(prev, key)
                    if parent[2]:
                        keep_best(merged, parent, count+size, links+link)
            optional = optional and not force
            widths[i] = max(widths[i], len(merged))
            partial = pareto(merged) if prune else merged
        return partial

    def extract(mandatory):
        plans = visit(0, mandatory)
        candidates = [(value, state) for state, (value, _) in plans.items()
                      if state[2] & (1 << start)]
        if not candidates:
            return dict(words=0, layers=[])
        value, key = max(candidates)
        selected = [(mandatory, key)]
        dag = []
        for i in range(len(layers)):
            rows = []
            children = {}
            for need, state in selected:
                edges = [-1]*width
                for m, req, child in visit(i, need)[state][1]:
                    edges[m] = children.setdefault((req, child), len(children))
                rows.append(edges)
            dag.append(rows)
            selected = list(children)
        return dict(words=value, layers=dag)

    rows = {name: extract(need) for name, need in (
        ("free", ()), ("zero", (0,)), ("both", (0, width-1)))}
    for transition in maps:
        transition.cache_clear()
    visit.cache_clear()
    return dict(modes=rows, widths=widths)


def audit(game, dag):
    """Independent language count and replay using an adversarial competing path."""
    layers, terminal, start = game
    if not dag:
        return None
    width = len(dag[0][0])
    count = len(layers[0][0])//width
    suffix = [None]*(len(layers)+1)
    suffix[-1] = [(terminal[1]-terminal[0], terminal[1]-terminal[0], 3, 1)]*width
    decisions = {}
    for i in reversed(range(len(layers))):
        suffix[i] = []
        for node, row in enumerate(dag[i]):
            extrema = []
            allowed = 3
            total = 0
            for m, child in enumerate(row):
                if child < 0:
                    continue
                lo, hi, flags, size = suffix[i+1][child]
                total += size
                for q in range(count):
                    j = q*width+m
                    costs = []
                    for p in (0, 1):
                        actions = layers[i][p][j]
                        scores = [min(v+f*r for v, f, _ in actions) for r in (lo, hi)]
                        valid = [edge for edge in actions if (1 << edge[1]) & flags
                                 and [edge[0]+edge[1]*r for r in (lo, hi)] == scores]
                        if valid:
                            decisions[i, node, j, p] = min(valid)
                        else:
                            allowed &= ~(1 << p)
                        costs.append(scores)
                    extrema.extend(v-u for u, v in zip(*costs, strict=True))
            suffix[i].append((min(extrema), max(extrema), allowed, total))
    live = {(0, start, start): 0}
    greedy = True
    for i, layer in enumerate(layers):
        nxt = {}
        for (node, p, rival), loss in live.items():
            for j, actions in enumerate(layer[p]):
                child = dag[i][node][j % width]
                if child < 0:
                    continue
                own = decisions[i, node, j, p]
                greedy &= own == min(actions)
                for cost, g, _ in layer[rival][j]:
                    key = child, own[1], g
                    gap = loss+own[0]-cost
                    nxt[key] = max(gap, nxt.get(key, gap))
        live = nxt
    assert max(gap+terminal[f]-terminal[g] for (_, f, g), gap in live.items()) == 0
    return suffix[0][0][3], greedy


def study():
    base, extra = profiles()
    result = {}
    for pool_name, games in (("base", base), ("all", base | extra)):
        game = pool(list(games.values()))
        group = {}
        for rescue in (False, True):
            rows = solve(game, 8, rescue)
            for name, plan in rows["modes"].items():
                if plan["words"]:
                    words, greedy = audit(game, plan["layers"])
                    assert words == plan["words"]
                    plan["greedy"] = greedy
                print(pool_name, rescue, name, plan["words"], plan.get("greedy"),
                      [len(r) for r in plan["layers"]], flush=True)
            group["rescue" if rescue else "start"] = rows
        result[pool_name] = dict(profiles=list(games), **group)
    return result


if __name__ == "__main__":
    text = json.dumps(study(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("branches.json").write_text(text)
