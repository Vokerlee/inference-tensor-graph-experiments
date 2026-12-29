"""Cross-check thresholds for changing the mask of block 7."""
from collections import Counter
import json
from pathlib import Path

from layout_apply import configuration
from layout_lookahead import evaluate, offline
from layout_portable import greatest
from layout_prefix_loss import offers
from layout_tail_check import cohort, incumbent


def force(game, word, cut):
    """Minimum complete costs through each layout at a specified cut."""
    layers, end, start = game
    before = {start: 0}
    for t, m in zip(layers[:cut], word[:cut], strict=True):
        new = {}
        for p, cost in before.items():
            for value, f, _ in t[p][m]:
                new[f] = min(new.get(f, cost+value), cost+value)
        before = new
    return {f: cost+offline(layers[cut:], end, f, word[cut:])[0] for f, cost in before.items()}


def independently_price(game, word, start):
    """Enumerate all physical exits after the insertion point."""
    layers, end, _ = game
    paths = [(start, 0)]
    for t, m in zip(layers[-len(word):], word, strict=True):
        paths = [(f, total+price) for p, total in paths for price, f, _ in t[p][m]]
    return min(total+end[p] for p, total in paths)


def check():
    data = json.loads(Path("docs/layout-switch.json").read_bytes())
    toy = configuration(data["profiles"]["demo"], 2)
    result = list(offers({"demo": toy}, data["incumbent"], 1))
    assert [(r["block"], r["excess"], r["increase"]) for r in result] == [(1, 0, 8), (2, 3, -2)]
    games = cohort()
    tables = {k: greatest(g)[0] for k, g in games.items()}
    plan = incumbent()
    choices = list(offers(games, plan, 7, [12]))
    assert len(choices) == 20
    hist = Counter()
    for row in choices:
        cut = row["block"]-1
        ref = row["prefix"]+(0,)*6
        new = ref[:cut]+(7,)+ref[cut+1:]
        for key, g in games.items():
            entry = row["profiles"][key]
            prefix = []
            state = 0
            for m in ref[:cut]:
                k, state = tables[key].issue(state, m)
                prefix.append(k)
            assert evaluate(*g, new, prefix+entry["kernels"]) == entry["price"]
            tail = independently_price(g, new[cut:], entry["entry"])
            assert tail+entry["prefix"] == entry["price"]
            base, altered = force(g, ref, cut), force(g, new, cut)
            assert min(base.values()) == entry["reference"] == base[entry["entry"]]
            assert min(altered.values()) == entry["optimum"]
            assert altered[entry["entry"]] == entry["price"]
            if cut == 6 and entry["price"] > entry["optimum"]:
                print("switch conflict", key, ref, "costs", base, altered,
                      "least worst excess", min(max(base[p]-min(base.values()),
                                                   altered[p]-min(altered.values())) for p in base))
        if row["increase"] <= 0:
            hist[row["excess"]] += 1
        if row["block"] == 7 or row["increase"] <= 0:
            print("switch opportunity", ref[0], ref[5], row["block"],
                  "excess", row["excess"], "increase", row["increase"])
    print("switch thresholds", sorted(hist.items()))
    for allowance in sorted(hist):
        per_prefix = Counter(row["prefix"] for row in choices if row["increase"] <= 0
                             and row["excess"] <= allowance)
        cover = sum(1024-(1024 >> n) for n in per_prefix.values())
        print("switch allowance", allowance, "coverage", cover)
        if allowance == 0:
            assert cover == 1024


if __name__ == "__main__":
    check()
