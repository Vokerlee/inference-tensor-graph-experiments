"""Compile one request policy for multiple launch-time kernel price tables.

Cost tables are known before dispatch and constant during a run. The same
mask stream must be admitted everywhere. Physical kernels stay local.
"""
from functools import cache
import json
from pathlib import Path
import sys

from layout_advice_test import ROOT
from layout_branches import profiles
from layout_guard import compile_guard
from layout_lookahead import transitions
from layout_union import test


def greatest(game):
    table, count = compile_guard(game)
    # A largest table need not contain all individually admissible words.
    # This equality certifies inclusion, including in the presence of ties.
    if test(game, 0, count=True) != count:
        raise ValueError("no greatest recovery language on this profile")
    return table, count


def common(tables):
    """Minimize the intersection by identical continuation languages."""
    if not tables:
        raise ValueError("empty set of price tables")
    width = len(tables[0].rows[0])
    signatures = {}

    @cache
    def visit(states):
        if all(s is None for s in states):
            return 0
        if any(s is None for s in states):
            raise ValueError("different numbers of blocks")
        row = []
        for m in range(width):
            steps = [t.rows[s][m] for s, t in zip(states, tables, strict=True)]
            if None in steps:
                row.append(None)
            else:
                row.append(visit(tuple(x[1] for x in steps)))
        assert row[0] is not None
        return signatures.setdefault(tuple(row), len(signatures)+1)

    root = visit((0,)*len(tables))
    # State 0 is terminal. Children are always numbered before parents.
    assert root == len(signatures)
    visit.cache_clear()
    return [()] + list(signatures)


def count(rows):
    sizes = [1]
    for row in rows[1:]:
        sizes.append(sum(sizes[x] for x in row if x is not None))
    return sizes[-1]


def best_product(rows):
    """Largest independent menu within the certified common language."""
    @cache
    def best(states):
        if states == (0,):
            return 1, ()
        assert 0 not in states
        choices = [m for m in range(len(rows[states[0]]))
                   if all(rows[s][m] is not None for s in states)]
        assert choices[0] == 0
        result = (0, ())
        for bits in range(1, 1 << len(choices), 2):
            picked = tuple(m for i, m in enumerate(choices) if bits >> i & 1)
            targets = tuple(sorted({rows[s][m] for s in states for m in picked}))
            size, plan = best(targets)
            result = max(result, (len(picked)*size, (picked,)+plan))
        return result

    result = best((len(rows)-1,))
    best.cache_clear()
    return result


def compare(rows, additional):
    """Count surviving words and find one shortest prefix to retract."""
    live = {(len(rows)-1, 0): (1, [])}
    lost = None
    while live and next(iter(live))[0]:
        following = {}
        for (u, s), (size, prefix) in live.items():
            for m, v in enumerate(rows[u]):
                if v is None:
                    continue
                step = additional.rows[s][m]
                if step is None:
                    if lost is None:
                        lost = prefix+[m]
                    continue
                key = v, step[1]
                old, example = following.get(key, (0, prefix+[m]))
                following[key] = old+size, example
        live = following
    assert set(live) <= {(0, None)}
    return sum(size for size, _ in live.values()), lost


def report(tables, held):
    rows = common(tables)
    size = count(rows)
    for t in tables:
        assert compare(rows, t) == (size, None)
    fixed, menus = best_product(rows)
    assert fixed <= size
    checks = {}
    for name, t in held.items():
        surviving, example = compare(rows, t)
        assert count(common(tables+[t])) == surviving
        checks[name] = dict(retained=surviving, excluded_prefix=example)
    # Count streams requesting only all-FP32 or all-INT8 blocks.
    binary = count([()]+[(r[0], r[7]) for r in rows[1:]])
    print(len(tables), size, fixed, len(rows)-1, binary, checks, flush=True)
    return dict(words=size, product=fixed, menus=menus, states=len(rows)-1,
                binary=binary, held=checks, transitions=rows)


def labeled():
    games = {}
    for sub in ("pilot", ""):
        for i in (1, 2):
            item = ROOT/"labeled"/sub/f"profile-{i}.json"
            p = json.loads(item.read_bytes())["model"]
            key = sub or "checked"
            games[f"{key}-{i}"] = transitions("axis", p["rows"], p["final_ns"])[:3]
    return games


def run():
    base, extra = profiles()
    all_games = {**base, **extra, **labeled()}
    sizes, tables = {}, {}
    for name, game in all_games.items():
        tables[name], sizes[name] = greatest(game)
    assert len(tables) == 24
    results = {}
    pairs = list(tables.values())
    for i, j in ((16, 20), (20, 22), (22, 24), (24, 24)):
        results[str(i)] = report(pairs[:i], dict(list(tables.items())[i:j]))
    results["pair"] = report(pairs[-2:], {})
    results["labeled"] = report(pairs[-4:], {})
    return dict(sizes=sizes, intersections=results)


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("portable.json").write_text(text)
