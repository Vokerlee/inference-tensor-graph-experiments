"""Compile veto-respecting precision decisions on top of a recoverable menu.

Compare minimum worst additional FP32 work against the best independent
per-layer interfaces. Work counts requested products or their nominal
multiply-accumulates, never predicted time or energy.
"""

from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

from layout_advice_test import ROOT
from layout_branches import profiles
from layout_guard import compile_guard
from layout_immediate import compile_immediate
from layout_synthesis import evaluate, options


def tasks():
    # One unit of nominal work equals 4 * 196 * 384 MACs.
    return {
        "whole": ((0, 7), (0, 1)),
        "products": (tuple(range(8)), tuple(m.bit_count() for m in range(8))),
        "macs": (tuple(range(8)), tuple(49*(m & 1)+384*(m >> 1).bit_count() for m in range(8))),
    }


def value_of(m, caps, weight):
    return weight[caps.index(m)]


def local(menu, caps, weight):
    worst, route = 0, []
    for j, a in enumerate(caps):
        best = min((weight[j]-value_of(m, caps, weight), m)
                   for m in menu if m in caps and m & ~a == 0)
        route.append(best[1])
        worst = max(worst, best[0])
    return worst, route


def independent(game, caps, weight):
    layers, end, start = game
    menus = [s for s in options(3, "alphabet") if 0 in s and set(s).issubset(caps)]
    values = {s: local(s, caps, weight)[0] for s in menus}
    d = end[1]-end[0]
    rows = {(d, d, 3): (0, ())}
    for layer in reversed(layers):
        update = evaluate(layer)
        previous = {}
        for record, (penalty, plan) in rows.items():
            for menu in menus:
                key = update(record, menu)
                if key[2]:
                    candidate = penalty+values[menu], (menu,)+plan
                    if key not in previous or candidate < previous[key]:
                        previous[key] = candidate
        rows = previous
    score, plan = min(value for record, value in rows.items() if record[2] & (1 << start))
    assert compile_immediate(game, plan) is not None
    assert score == sum(values[s] for s in plan)
    return score, plan


def adaptive(table, caps, weight, greedy=False):
    policy = {}

    @cache
    def visit(s):
        if s is None:
            return 0
        worst = 0
        row = []
        for j, a in enumerate(caps):
            candidates = []
            for m in table.menu(s):
                if m not in caps or m & ~a:
                    continue
                _, nxt = table.issue(s, m)
                loss = weight[j]-value_of(m, caps, weight)
                total = loss+visit(nxt)
                candidates.append((loss if greedy else total, loss, m, total))
            _, _, best, value = min(candidates)
            row.append(best)
            worst = max(worst, value)
        policy[s] = row
        return worst

    value = visit(0)
    return value, policy


def audit(table, policy, caps, weight):
    """Propagate the largest actual loss to each reachable state."""
    frontier = {0: (0, [])}
    while None not in frontier:
        nxt = {}
        for s, (value, word) in frontier.items():
            for a, m in zip(caps, policy[s], strict=True):
                assert m in caps and not m & ~a
                _, destination = table.issue(s, m)
                new = value + value_of(a, caps, weight)-value_of(m, caps, weight)
                if destination not in nxt or new > nxt[destination][0]:
                    nxt[destination] = new, word+[a]
        frontier = nxt
    assert len(frontier) == 1
    return frontier[None]


def small():
    # A reset pair with a binary request and a forced FP32 continuation.
    first = [[(0, 0, 0), (1, 1, 1)], [(1, 1, 2)]]
    last = [[[(0, 0, 3)], [(4, 0, 4)]], [[(3, 0, 5)], [(0, 0, 6)]]]
    table, _ = compile_guard(([[first, first], last], (0, 0), 0))
    policies = []
    for decisions in product(*(table.menu(s) for s in range(len(table.rows)))):
        policy = {s: [0, m] for s, m in enumerate(decisions)}
        policies.append(audit(table, policy, (0, 1), (0, 1))[0])
    assert min(policies) == adaptive(table, (0, 1), (0, 1))[0]


def run():
    small()
    packed = json.loads((ROOT/"recovery"/"guard.json").read_bytes())["profiles"]
    recovery = json.loads((ROOT/"recovery"/"recovery.json").read_bytes())["known"]
    base, extra = profiles()
    rows = {}
    for name, game in (base | extra).items():
        table, count = compile_guard(game)
        assert count == recovery[name]["rescue"]["paths"]
        assert table.pack().hex() == packed[name]["packed"]
        row = {}
        for key, (caps, weight) in tasks().items():
            fixed, menus = independent(game, caps, weight)
            better, decision = adaptive(table, caps, weight)
            direct, naive = adaptive(table, caps, weight, True)
            assert direct == audit(table, naive, caps, weight)[0]
            check, witness = audit(table, decision, caps, weight)
            assert check == better <= min(fixed, direct)
            row[key] = dict(fixed=fixed, conditional=better, greedy=direct,
                            menus=menus, witness=witness)
        print(name, *(tuple(r[k] for k in ("fixed", "conditional", "greedy"))
                      for r in row.values()), flush=True)
        rows[name] = row
    return rows


if __name__ == "__main__":
    text = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == text
    else:
        Path("service.json").write_text(text)
