"""Audit fixed-path price sensitivity and paired, repeated dispatch times."""

from fractions import Fraction
import gzip
from itertools import product
import json
from statistics import median

from layout_hand_check import DATA
from layout_hand_rules import programs
from layout_lookahead import evaluate, offline
from layout_query_check import requests
from layout_tail_check import cohort, execute
from layout_veto import replay


def charges(game, program, votes):
    """Price a frozen path, using one charge per block and a terminal charge."""
    masks, kernels, _ = execute(program, votes)
    layers, terminal, layout = game
    items = {}
    for i, (layer, mask, kernel) in enumerate(zip(layers, masks, kernels, strict=True)):
        (edge,) = [choice for choice in layer[layout][mask] if choice[2] == kernel]
        items[i, layout, mask, kernel] = edge[0]
        layout = edge[1]
    items[len(layers), layout] = terminal[layout]
    assert sum(items.values()) == evaluate(*game, masks, kernels) == offline(*game, masks)[0]
    return items


def radius(reference, candidate, group_by_block):
    """Return the largest safe relative perturbation in [0,1] and its witness."""
    changes = {}
    for key in reference.keys() | candidate.keys():
        group = key[0] if group_by_block else key
        delta = candidate.get(key, 0) - reference.get(key, 0)
        changes[group] = changes.get(group, 0) + delta
    slack = -sum(changes.values())
    slope = sum(map(abs, changes.values()))
    assert slack >= 0
    bound = min(Fraction(slack, slope), 1) if slope else Fraction(1)

    def stress(r):
        def price(items):
            total = 0
            for key, value in items.items():
                sign = 1 if changes[key[0] if group_by_block else key] > 0 else -1
                total += value * (1 + sign * r)
            return total
        return price(candidate) - price(reference)

    assert stress(bound) <= 0
    if bound < 1:
        assert stress(bound) == 0 < stress((1 + bound) / 2)
    return bound, slack, slope


def audit_prices():
    rows = []
    for name, (game, blobs) in zip(cohort(), programs(), strict=True):
        # The protected single-change policy consults only votes 1, 6 and 7.
        for first, sixth, seventh in product((0, 1), repeat=3):
            word = (first, 0, 0, 0, 0, sixth, seventh) + (0,) * 5
            bits = first + 32 * sixth + 64 * seventh
            assert requests(blobs["fixed"], bits) == 33
            assert requests(blobs["once"], bits) == 33 + 64 * sixth
            left = charges(game, blobs["fixed"], word)
            right = charges(game, blobs["once"], word)
            assert (left != right) == bool(sixth and seventh)
            independent = radius(left, right, False)
            common = radius(left, right, True)
            assert independent[0] <= common[0]
            if left != right:
                rows.append((name, first, independent, common))
    assert len(rows) == 48
    for idx, label in ((2, "transition"), (3, "block")):
        worst = min(rows, key=lambda row: row[idx])
        r, slack, slope = worst[idx]
        print("margin", label, worst[:2], "slack", slack, "slope", slope,
              "radius", str(r), f"{100 * float(r):.6f}%")
        for percent in (1, 5, 10):
            affected = [row for row in rows if row[idx][0] < Fraction(percent, 100)]
            print("exposed", label, percent, len(affected), len({r[0] for r in affected}))


def measurements(folder, game):
    programs_hex = json.loads((folder / "tables.json").read_bytes())
    rows = {}
    with gzip.open(folder / "final.jsonl.gz") as stream:
        for line in stream:
            name, label, rank, methods = json.loads(line)
            assert name not in rows and set(methods) == set(programs_hex) | {"fp32"}
            for method, (votes, tests, prediction, cost, optimal, times) in methods.items():
                assert len(times) == 3 and all(t > 0 for t in times)
                assert 0 <= prediction < 1000 and not votes & ~tests
                if method == "fp32":
                    assert votes == tests == 0
                    masks = [0] * 12
                else:
                    blob = bytes.fromhex(programs_hex[method])
                    masks, path = replay(blob, votes)
                    assert tests == requests(blob, votes)
                    assert cost == evaluate(*game, masks, path)
                assert cost >= optimal == offline(*game, masks)[0]
            assert methods["once"][3] <= methods["fixed"][3]
            rows[name] = (label, rank, methods)
    assert len(rows) == 1369
    return rows, programs_hex


def audit_timings():
    game = list(cohort().values())[-1]
    baseline, codes = measurements(DATA / "last", game)
    for name in ("last", "allowances", "replication"):
        current, current_codes = measurements(DATA / name, game)
        assert current.keys() == baseline.keys()
        if name == "replication":
            assert codes == current_codes
        for key in current:
            assert current[key][:2] == baseline[key][:2]
        for method in ("once", "continued"):
            pairs = [(m["fixed"][-1], m[method][-1]) for _, _, m in current.values()]
            ratios = [median(a) / median(b) for a, b in pairs]
            repeat = [median(a[i] / b[i] for a, b in pairs) for i in range(3)]
            different = sum(m[method][2] != baseline[key][2][method][2]
                            for key, (_, _, m) in current.items())
            print("paired", name, method, "median", round(median(ratios), 6),
                  "repeats", [round(v, 6) for v in repeat],
                  "faster", sum(r > 1 for r in ratios), "changed_vs_first", different)


if __name__ == "__main__":
    audit_prices()
    audit_timings()
