"""Find small certificate sets against fixed-position precision flags.

Three groups of one-bit changes are separated by the 2nd, 6th and
10th decisions. All differences after an earlier decision remain
invisible there if the corresponding flags have not been released
by their own cut. Optimize over a small family of base words only.
"""

from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
import sys

from layout_advice_test import REPLAY, optima
from layout_lookahead import transitions


CUTS = (2, 6, 10)
GROUPS = ((6, 7, 8), tuple(range(18, 24)), (30, 31))


def flip(word, axes, digits):
    changed = list(word)
    for bit, value in zip(axes, digits, strict=True):
        changed[bit//3] ^= value << (bit%3)
    return tuple(changed)


def load():
    data = json.loads((REPLAY/"axis-2-0.json").read_bytes())
    return transitions("axis", data["rows"], data["final_ns"])[:3]


def search(game):
    @cache
    def exits(word):
        return optima(game, word)[1]

    def cube(axes, seed):
        variants = [flip(seed, axes, bits) for bits in product(range(2), repeat=3)]
        def members(indices, i):
            if i == len(CUTS) or len(indices) <= 1:
                return indices
            halves = [[j for j in indices if ((j >> (2-i)) & 1) == digit] for digit in (0, 1)]
            alternatives = [members(half, i+1) for half in halves]
            for f in (0, 1):
                joined = []
                for half, layout in zip(halves, (f, 1-f)):
                    chosen = [j for j in half if exits(variants[j])[CUTS[i]-1] == {layout}]
                    joined.extend(members(chosen, i+1))
                alternatives.append(joined)
            return max(alternatives, key=len)

        return members(list(range(8)), 0)

    seeds = []
    for axes in product(*GROUPS):
        for m9, m8, m10, c in product((0, 2, 1, 3, 4, 5, 6, 7), (0, 2), (0, 2), (0, 3, 5)):
            word = [0, 0, 0, 0, 2, 0, 0, m8, m9, m10, 0, 0]
            for bit in axes[:2]:
                if bit % 3 == 0:
                    word[bit//3] = 3
            word[axes[2]//3] = c
            keep = cube(axes, tuple(word))
            if len(keep) > 4:
                seeds.append(dict(axes=axes, base="".join(map(str, word)), members=keep))
                break
    return seeds


def verify(game, seeds):
    certified = set()
    for item in seeds:
        axes = tuple(item["axes"])
        assert len(axes) == 3 and all(a in group for a, group in zip(axes, GROUPS))
        base = tuple(map(int, item["base"]))
        vertices = [flip(base, axes, b) for b in product(range(2), repeat=3)]
        vertices = [vertices[n] for n in item['members']]
        answers = {w: optima(game, w)[1] for w in vertices}
        assert len(answers) >= 5
        # A first-cut pair that differs nowhere else rules out exposing
        # just two raw future flags without any hint in the first byte.
        assert any(flip(w, axes, (1, 0, 0)) in answers for w in answers)
        for w, v in combinations(vertices, 2):
            first = next(i for i, (x, y) in enumerate(zip(w, v)) if x != y)
            cut = CUTS[next(i for i, z in enumerate(axes) if z//3 == first)]
            assert answers[w][cut-1].isdisjoint(answers[v][cut-1])
        certified.add(axes)
    assert certified == set(product(*GROUPS))
    print("verified cubes", len(certified), flush=True)
    for i, group in enumerate(GROUPS):
        print(i, "supported axes", sorted({axes[i] for axes in certified}), flush=True)

    # Three flags of block 3 cannot all arrive beside the six current
    # flags in the first byte. At least one arbitrary hint is then necessary.
    # This leaves at most five raw future flags by 6 and one by 10.
    # Try all choices of these favorable upper bounds for the sender.
    covered = 0
    total = 0
    for visible in product(*(combinations(group, size) for group, size in zip(GROUPS, (2, 5, 1)))):
        total += 1
        covered += any(all(a not in seen for a, seen in zip(axes, visible)) for axes in certified)
    print("coverage", covered, total, flush=True)
    return covered == total


if __name__ == "__main__":
    game = load()
    if len(sys.argv) > 1:
        assert verify(game, json.loads(Path(sys.argv[1]).read_bytes()))
    else:
        seeds = search(game)
        assert verify(game, seeds)
        Path("cubes.json").write_text(json.dumps(seeds, indent=2)+"\n")
