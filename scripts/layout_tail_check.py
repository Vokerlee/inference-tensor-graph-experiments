"""Audit query counts, price bounds and all possible single approvals."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from layout_apply import configuration
from layout_branches import profiles
from layout_deploy import bind
from layout_lookahead import evaluate, offline
from layout_portable import common, greatest, labeled
from layout_protect import protect
from layout_reactive import robust
from layout_tail import compile_tail


def execute(blob, bits):
    state = checks = 0
    masks, kernels = [], []
    for i, a in enumerate(bits):
        pos = 6*state
        if blob[pos:pos+3] != blob[pos+3:pos+6]:
            checks += 1
        mask, k, state = blob[pos+3*a:pos+3*a+3]
        assert (state == 255) == (i+1 == len(bits))
        assert not mask or a
        masks.append(mask)
        kernels.append(k)
    return tuple(masks), kernels, checks


def short_example():
    data = json.loads(Path("docs/layout-prices.json").read_bytes())["profiles"]["demo"]
    game = configuration(data, 2)
    for budget in (0, 1, 2):
        report, (blob,) = compile_tail([game], [0, 0], 1, budget)
        assert report["changed"] == (0, 2, 3)[budget]
        assert report["tests_for_full_coverage"] == 2
        assert sum(any(execute(blob, b)[0]) for b in product((0, 1), repeat=2)) == report["changed"]
    # Independent exhaustive optimization. Each binary decision tree on
    # a suffix can skip, test and veto, or test and issue on approval.
    def optimum(eligible, cap):
        if not eligible:
            return 0
        remaining = eligible[1:]
        skip = 2*optimum(remaining, cap)
        if not cap:
            return skip
        missed = optimum(remaining, cap-1)
        approved = (1 << len(remaining)) if eligible[0] else missed
        return max(skip, missed+approved)

    for n in range(1, 8):
        for sites in product((0, 1), repeat=n):
            for cap in range(n+1):
                assert optimum(sites, cap) == (1 << n)-(1 << (n-min(cap, sum(sites))))


def cohort():
    first, extra = profiles()
    return {**first, **extra, **labeled()}


def incumbent():
    return (7, 0, 0, 0, 0, 7)+(0,)*6


def verify(games, plan, program, limit, changed):
    probe_counts = Counter()
    fees = []
    first_change = Counter()
    for bits in product((0, 1), repeat=12):
        old = tuple(h*a for h, a in zip(plan, bits, strict=True))
        issued = None
        for g, blob in zip(games, program, strict=True):
            new, route, checks = execute(blob, bits)
            assert new[:6] == old[:6] and new[-1] == 0
            assert issued is None or issued == new
            issued = new
            extra = checks-2
            assert 0 <= extra <= limit
            price = evaluate(*g, new, route)
            base = offline(*g, old)[0]
            assert price == offline(*g, new)[0] <= base
            if extra > 1:
                fees.append(Fraction(base-price, extra-1))
        probe_counts[extra] += 1
        if issued != old:
            first_change[next(j+1 for j in range(12) if issued[j] != old[j])] += 1
    assert sum(first_change.values()) == changed
    print("extra probes", sorted(probe_counts.items()), "first", sorted(first_change.items()),
          "fee threshold", min(fees, default=None))


def check():
    short_example()
    games = list(cohort().values())
    plan = incumbent()
    tables = [greatest(g)[0] for g in games]
    menus = common(tables)
    sets = []
    for group in ([g] for g in games):
        report, _ = compile_tail(group, plan, 7, 5, [12])
        sets.append(report["tests_for_full_coverage"])
    print("separate profiles", sorted(Counter(sets).items()))
    report, single = compile_tail(games, plan, 7, 1, [12])
    assert len(games) == 24
    print("tail", report)
    assert report["cut"] == 6 and report["changed"] == 1024
    assert report["tests_for_full_coverage"] == 1
    assert report["offers"] == {0: 2, 1: 2}
    for bits in product((0, 1), repeat=12):
        expected = tuple(h*a for h, a in zip(plan, bits, strict=True))
        expected = expected[:6]+(7*bits[5]*bits[6],)+(0,)*5
        masks, _, tests = execute(single[0], bits)
        assert masks == expected and tests == 2+bits[5]
    verify(games, plan, single, 1, report["changed"])
    feedback, _ = robust(games, menus, plan, (0, 7))
    protected = [protect(bind(t, feedback), plan, [12]) for t in tables]
    verify(games, plan, protected, 5, report["changed"])


if __name__ == "__main__":
    check()
