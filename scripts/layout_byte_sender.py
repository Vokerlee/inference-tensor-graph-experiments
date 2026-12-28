"""Exact sender delay for five freely placed bytes on two ResMLP profiles.

One fixed calendar per profile, the same calendar on every word.
The consumer decodes each group of requests and its exit layout
before the group's first block. The encoder has bounded preview.
"""

from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import ROOT, optima
import layout_hint_cut as hint
from layout_lookahead import extrema, step


def releases(name, game):
    """Derive necessary observations from individual pairs, preserving ties."""
    pairs = json.loads((ROOT/"advance/advance.json").read_bytes())[name]["witnesses"]
    required = list(range(1, 13))
    for pair in pairs:
        cut = pair["cut"]
        a, b = pair["words"]
        assert len(a) == len(b) == 12 and a[:cut] == b[:cut]
        assert optima(game, a)[1][cut-1].isdisjoint(optima(game, b)[1][cut-1])
        first = next(i for i, (x, y) in enumerate(zip(a, b), 1) if x != y)
        required[cut-1] = max(required[cut-1], first)
    return required


def calendars(required, h):
    """Each cut needs its raw information volume and the relevant observation."""
    for tail in combinations(range(2, 13), 4):
        days = (1,)+tail
        if all(3*i <= 8*sum(t <= i for t in days) and
               j <= h+max(t for t in days if t <= i)
               for i, j in enumerate(required, 1)):
            yield days


class Cuts:
    """Prove a unique exit across all completions for each requested cut."""

    def __init__(self, game):
        self.base = Advice(game)
        self.layers, end, _ = game
        self.bounds = extrema(self.layers, end)

    def state(self, word):
        u = self.base.root
        for i, m in enumerate(word):
            u = self.base.steps[i][u][m][0]
        return u

    @cache
    def exit(self, cut, u, preview):
        lo, hi = self.bounds[cut+len(preview)]
        for j in reversed(range(len(preview))):
            lo, hi = sorted(step(self.layers[cut+j], preview[j], d) for d in (lo, hi))
        # Strict uniqueness makes the independently decoded cuts compatible.
        if u[0] < u[1]+lo:
            return 0
        assert u[0] > u[1]+hi, (cut, u, preview)
        return 1

    def prove(self, cut, seen):
        assert cut <= seen <= 12
        for u in self.base.needs[cut]:
            for preview in product(range(8), repeat=seen-cut):
                self.exit(cut, u, preview)

    def resolve(self, cut, word):
        return self.exit(cut, self.state(word[:cut]), word[cut:])


def encode_pair(cuts):
    """Two byte values from a ternary class and a nine-way final label."""
    # The first class contains 27 pairs. Split the other 37 in sorted
    # order after 27 pairs. Each class fits in 27*9 second symbols.
    groups = [[], []]
    for a, b in product(range(8), repeat=2):
        zero = a in (2, 4, 6) or (a == 0 and b in (2, 4, 6))
        groups[int(not zero)].append((a, b))
    groups = [groups[0], groups[1][:27], groups[1][27:]]
    labels = [(0, 0), (0, 1), (1, 1)]+[(m, 0) for m in range(2, 8)]
    encoder = {pair: (j, k) for j, items in enumerate(groups) for k, pair in enumerate(items)}
    assert list(map(len, groups)) == [27, 27, 10] and len(encoder) == 64
    lower = []
    for head in product(range(8), repeat=2):
        outputs = set()
        for tail in product(range(8), repeat=4):
            x = head+tail
            f, g = cuts.resolve(2, x[:4]), cuts.resolve(5, x)
            # Byte one uses only requests one through four.
            j, k = encoder[x[2:4]]
            a = 3*(8*x[0]+x[1])+j
            b = 9*k+labels.index((x[4], g))
            assert 0 <= a < 192 and 0 <= b < 243
            # Verify the received requests and both required exits.
            index, category = divmod(a, 3)
            first = divmod(index, 8)
            exit_two = int(first[1] == 1 or (first[1] == 0 and category != 0))
            pair = groups[category][b//9]
            mask, exit_five = labels[b%9]
            assert first+pair+(mask,) == x[:5] and (exit_two, exit_five) == (f, g)
            outputs.add((x[2:5], g))
        # Given the two due requests the second byte can distinguish at
        # most 256 of these outputs for any one initial symbol.
        lower.append(len(outputs))
    print("required outputs per head", sorted(set(lower)), flush=True)
    assert lower == [560]*64
    return dict(first=192, lower=64*((560+255)//256), observations=8**6,
                groups=groups, labels=labels, outputs_per_head=560)


def suffix(cuts, start, days, h):
    """Fill bytes with due flags, exit hints and then earliest unsent flags."""
    sent = 3*(start-1)
    result = []
    for day, after in zip(days, days[1:]+(13,), strict=True):
        cut = after-1
        seen = min(day+h, 12)
        include = cut != 12
        if include:
            cuts.prove(cut, seen)
        stop = min(sent+8-int(include), 36)
        assert 3*cut <= stop <= 3*seen
        result.append(dict(day=day, flags=list(range(sent, stop)), exit=cut if include else None))
        sent = stop
    assert sent == 36
    return result


def compare(name):
    game = hint.prices(name)
    cuts = Cuts(game)
    required = releases(name, game)
    assert not list(calendars(required, 2))
    candidates = list(calendars(required, 3))
    print(name, "required", required, "at h=3", candidates, flush=True)
    report = dict(required=required, candidates=candidates)
    if name == "axis-2-0":
        assert candidates == [(1, 3, 6, 7, 9)]
        report["pair"] = encode_pair(cuts)
        report["tail"] = suffix(cuts, 6, (6, 7, 9), 3)
        report["raw"] = suffix(cuts, 1, (1, 3, 5, 7, 9), 4)
        # Through block 5 only one hint bit fits. Through block 2
        # at most two of the future flags have arrived. If one
        # early flag is absent, its triangle forces a hint by 2.
        # Then all later flags are necessarily absent at cut 5.
        previous = hint.CONFIG[name]
        try:
            hint.CONFIG[name] = (2, 5)
            triples = hint.discover(name)
            hint.verify(name, triples)
        finally:
            hint.CONFIG[name] = previous
        assert len({a for a, _, _ in triples}) >= 3
        report["triples"] = triples
    else:
        report["raw"] = suffix(cuts, 1, (1, 3, 5, 8, 10), 3)
    return report


if __name__ == "__main__":
    data = {n: compare(n) for n in ("axis-2-0", "axis-2-1")}
    if len(sys.argv) > 1:
        assert json.loads(json.dumps(data)) == json.loads(Path(sys.argv[1]).read_bytes())
    else:
        Path("calendar.json").write_text(json.dumps(data, indent=2)+"\n")
