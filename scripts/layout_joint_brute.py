"""An independent exhaustive test of fixed packet calendars on small chains."""

from itertools import product
from random import Random

from layout_advice import Advice
from layout_joint_stream import JointStream


def legal_codes(game, widths):
    """Enumerate all sets of words a single decoding tree can serve."""
    layers, end, start = game
    words = list(product(range(2), repeat=len(layers)))
    paths = {}
    for w in words:
        def choices(prefix, p, total):
            if len(prefix) == len(w):
                yield total + end[p], prefix
                return
            i = len(prefix)
            for price, f, _ in layers[i][p][w[i]]:
                yield from choices(prefix+((w[i], f),), f, total+price)

        routes = list(choices((), start, 0))
        best = min(c for c, seq in routes)
        for c, seq in routes:
            if c == best:
                paths[seq] = 1 << words.index(w)

    def visit(prefix, candidates):
        i = len(prefix)
        if i == len(layers):
            return {paths[prefix]}
        groups = {}
        for path in candidates:
            groups.setdefault(path[i], []).append(path)
        # One packet symbol fixes one request and one exit. The other
        # packet symbols can each make a different choice.
        one = set()
        for pair, group in groups.items():
            one.update(visit(prefix+(pair,), group))
        possible = {0}
        for _ in range(1 << widths[i]):
            updated = possible | {a | b for a in possible for b in one}
            if updated == possible:
                break
            possible = updated
        return possible

    return (1 << len(words))-1 in visit((), list(paths))


def audit():
    rng = Random(37801)
    checked = 0
    feasible = 0
    for _ in range(80):
        def row():
            return [(rng.randrange(4), f, f)
                    for f in rng.choice(((0,), (1,), (0, 1), (0, 1)))]
        game = ([[[row(), row()] for _ in range(2)] for _ in range(3)],
                (rng.randrange(3), rng.randrange(3)), rng.randrange(2))
        base = Advice(game)
        for widths in product(range(3), repeat=3):
            tree = JointStream(base, widths)
            assert legal_codes(game, widths) == (tree.count == 1)
            if tree.count == 1:
                codes = set()
                for w in product(range(2), repeat=3):
                    code = tree.encode(w)
                    assert tuple(m for m, k, f in tree.decode(code)) == w
                    codes.add(code)
                assert len(codes) == 8
                feasible += 1
            checked += 1
    print(checked, "calendars checked by decoding-tree enumeration,", feasible, "feasible")


if __name__ == "__main__":
    audit()
