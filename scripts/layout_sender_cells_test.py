"""Compare the cell criterion with top-down enumeration of physical paths."""

from functools import cache
from itertools import product
from random import Random

from layout_sender_cells import valid


def tree(game, widths, h):
    """A decoding tree must serve indistinguishable words together."""
    layers, end, start = game
    n = len(layers)
    words = tuple(product(*(range(len(layer[0])) for layer in layers)))

    @cache
    def best(w, i, p):
        if i == n:
            return end[p]
        return min(c+best(w, i+1, f) for c, f, _ in layers[i][p][w[i]])

    @cache
    def possible(i, p, active):
        if i == n:
            return True
        atoms = {}
        for w in active:
            atoms.setdefault(w[:i+1+h], []).append(w)
        groups = list(atoms.values())
        symbols = []
        for mask in range(1, 1 << len(groups)):
            chosen = tuple(w for j, group in enumerate(groups) if mask & (1 << j) for w in group)
            if len({w[i] for w in chosen}) != 1:
                continue
            for c, f, _ in layers[i][p][chosen[0][i]]:
                if all(c+best(w, i+1, f) == best(w, i, p) for w in chosen):
                    if possible(i+1, f, chosen):
                        symbols.append(mask)
                        break
        cover = {0}
        for _ in range(1 << widths[i]):
            cover |= {a | b for a in cover for b in symbols if not a & b}
        return (1 << len(groups))-1 in cover

    return possible(0, start, words)


def split_example():
    """A request revealed one step ahead fixes the optimal exit.

    Four blocks take eight possible requests each. The sender needs
    two future requests at a 5,3,3,3 bit budget, despite that local rule.
    """
    codes = set()
    for first, a, b, c in product(range(8), repeat=4):
        # The second packet prefix has one group for b=0 and two for b>0.
        group = (b+3)//4
        # The first prefix uses one class for a=0, three for a>0.
        slot = 3*(a-1)+group if a else group
        initial = 4*first + (1+slot//8 if a else 0)
        second = slot % 8
        third = 2*((b-1) % 4 if b else 0) + int(c == 0)
        code = initial, second, third, c
        assert code not in codes and initial < 32 and max(code[1:]) < 8
        codes.add(code)
        # Decode the request and its optimal exit using only packets so far.
        head, batch = divmod(initial, 4)
        assert head == first and (batch == 0) == (a == 0)
        offset = (batch-1)*8 + second if batch else second
        out_a = 1+offset//3 if batch else 0
        bucket = offset % 3
        assert out_a == a and (bucket == 0) == (b == 0)
        out_b = 4*(bucket-1)+third//2+1 if bucket else 0
        assert out_b == b and third % 2 == int(c == 0)
    return len(codes)


def audit():
    rng = Random(13491)
    totals = [0]*3
    for _ in range(24):
        def row():
            return [(rng.randrange(4), f, f)
                    for f in rng.choice(((0,), (1,), (0, 1), (0, 1)))]
        game = ([[[row(), row()] for _ in range(2)] for _ in range(3)],
                (rng.randrange(3), rng.randrange(3)), rng.randrange(2))
        for widths in product(range(3), repeat=3):
            values = []
            for h in range(3):
                result = valid(game, widths, h)
                assert result == tree(game, widths, h)
                totals[h] += result
                values.append(result)
            assert values == sorted(values)
    print("1944 cell tests, feasible counts", totals, "explicit words", split_example())


if __name__ == "__main__":
    audit()
