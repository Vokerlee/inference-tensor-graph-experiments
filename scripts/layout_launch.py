"""First-kernel minimax launch when all later requests arrive during it.

Times in this script are profiled integer nanoseconds. No controller
arrival rate is inferred from measurements. We compute its breakpoints.
"""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import random
import sys

from layout_controller_test import words
from layout_cuts import extend
from layout_lookahead import offline, transitions


def alternatives(layers, terminal, start, nominal):
    """Price the best path conditional on each feasible first exit."""
    for word in words(layers, nominal):
        tail = terminal
        for i in reversed(range(1, len(word))):
            tail = extend(layers[i], tail, word[i], True)
        costs = {}
        for price, layout, _ in layers[0][start][word[0]]:
            value = price+tail[layout]
            costs[layout] = min(value, costs.get(layout, value))
        minimum = min(costs.values())
        assert minimum == offline(layers, terminal, start, word)[0]
        yield word, {f: c-minimum for f, c in costs.items()}


def frontier(layers, terminal, start, nominal):
    """The first mask arrives at time zero. Wait j additional periods."""
    nominal = tuple(nominal)
    profiles = list(alternatives(layers, terminal, start, nominal))
    prices = []
    for j in range(len(nominal)):
        same = [costs for word, costs in profiles if word[:j+1] == nominal[:j+1]]
        exit_cost, layout = min((max(row[f] for row in same), f) for f in same[0])
        if not prices or exit_cost < prices[-1][1]:
            prices.append((j, exit_cost, layout))
        if not exit_cost:
            break
    assert prices[-1][1] == 0
    return prices


def envelope(points, limit):
    """Find exact lower-hull intervals intersecting the guaranteed rate range."""
    cuts = {Fraction(0), limit}
    for (a, b, _), (c, d, _) in combinations(points, 2):
        x = Fraction(b-d, c-a)
        if 0 < x < limit:
            cuts.add(x)
    edges = sorted(cuts)
    pieces = []
    for lo, hi in zip(edges, edges[1:]):
        _, line = min((j*(lo+hi)+2*v, (j, v, f)) for j, v, f in points)
        if not pieces or pieces[-1][1] != line:
            pieces.append((lo, line))
    return pieces


def game(layers, terminal, start, nominal, arrivals):
    """Finite extensive-form oracle. Evaluate every possible stopping time."""
    candidates = list(words(layers, nominal))
    excess = {}
    for w in candidates:
        optimum, _ = offline(layers, terminal, start, w)
        for c, f, k in layers[0][start][w[0]]:
            tail = offline(layers[1:], terminal, f, w[1:])[0] if len(w) > 1 else terminal[f]
            excess[w, k] = c+tail-optimum

    def choose(active, i):
        commit = min(max(excess[w, k] for w in active)
                     for _, _, k in layers[0][start][active[0][0]])
        launch = arrivals[i]+commit
        if i+1 == len(layers):
            return launch
        wait = reveal(active, i+1)
        return min(launch, wait)

    def reveal(active, i):
        unique = {w[i] for w in active}
        return max(choose([w for w in active if w[i] == mask], i) for mask in unique)

    return reveal(candidates, 0)


def audit():
    rng = random.Random(4637)
    checked = 0
    for n in range(2, 9):
        for _ in range(60):
            def actions(i):
                layouts = rng.choice([(0,), (1,), (0, 1), (0, 1)])
                return tuple((rng.randrange(11)+(10*n if not i else 0), f, k)
                             for k, f in enumerate(layouts))

            layers = [[[actions(i) for _ in range(2)] for _ in range(2)] for i in range(n)]
            args = layers, (rng.randrange(7), rng.randrange(7)), rng.randrange(2)
            nominal = [rng.randrange(2) for _ in layers]
            releases = [0]
            for i in range(1, n):
                releases.append(releases[-1]+rng.randrange(9))
            bound = min(releases[j]+r for j, r, _ in frontier(*args, nominal))
            assert bound == game(*args, nominal, releases)
            checked += 1
    return checked


def main(folder):
    result = dict(checked=audit(), profiles={})
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        layers, terminal, start = transitions(name, data["rows"], data["final_ns"])[:3]
        first = min(c for actions in layers[0][start] for c, _, _ in actions)
        limit = Fraction(first, len(layers)-1)
        assert limit > 0
        row = dict(first_ns=first, max_step_ns=str(limit), cases={})
        for label in ("0", "25", "50", "100"):
            nominal = data["words"][label]
            args = layers, terminal, start, nominal
            points = frontier(*args)
            pieces = [(str(x), t) for x, t in envelope(points, limit)]
            row["cases"][label] = dict(points=points, envelope=pieces)
            for x in {limit, limit/2, *(Fraction(y) for y, _ in pieces)}:
                arrivals = [j*x for j in range(len(layers))]
                assert game(*args, arrivals) == min(j*x+r for j, r, _ in points)
        result["profiles"][path.stem] = row
        print(path.stem, row, flush=True)
    assert len(result["profiles"]) == 8
    Path("launch.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
