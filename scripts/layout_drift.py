"""Sharp timing perturbations for a frozen ResMLP dispatcher.

All prices are integers in ns. Multipliers and breakpoints are rational.
Run in the experiments repository or in the extracted verification kit.
"""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

from layout_controllers import compile_table
from layout_hidden import combine
from layout_table import Dispatcher


DATA = Path("reports/statistics")
REPLAY = DATA/"2026-12-28-layout-lookahead"/"replay"
REPORT = DATA/"2026-12-28-layout-dispatch"


def read(path):
    return json.loads(path.read_bytes())


def charges(prices, incoming, kernel):
    """Key by the actual priced item. A shared item cancels exactly."""
    result = {kernel: prices["cost"][kernel]}
    if incoming != int(kernel >= 9):
        result[27+incoming] = prices["transpose"][incoming]
    return result


def difference(left, right, mode):
    delta = [left.get(k, 0)-right.get(k, 0) for k in left.keys() | right.keys()]
    total = sum(delta)
    return total, abs(total) if mode == "block" else sum(map(abs, delta))


def graph(dispatch, layers, profile, mode):
    """Layered product of the frozen dispatcher and an arbitrary rival."""
    h, n, size = dispatch.h, dispatch.n, dispatch.size
    roots = [(dispatch.first(j), prefix, 0, 0)
             for j, prefix in enumerate(product(range(size), repeat=h))]
    states = dict.fromkeys(roots)
    stages = []
    for i, stage in enumerate(layers):
        new, edges = {}, []
        prices = profile["rows"][i]
        options = {(p, k): charges(prices, p, k) for p in (0, 1) for k in range(27)}
        for src, (row, pending, p, q) in enumerate(states):
            for m in range(size if i+h < n else 1):
                letter, *rest = pending+((m,) if i+h < n else ())
                chosen, link = dispatch.transition(i, row, m)
                f, = [e[2] for e in stage[p][letter] if e[3] == chosen]
                for _, _, g, k in stage[q][letter]:
                    key = link, tuple(rest), f, g
                    dst = new.setdefault(key, len(new))
                    base, slope = difference(options[p, chosen], options[q, k], mode)
                    edges.append((src, dst, base, slope, letter, k))
        stages.append((len(new), edges))
        states = new
    terminal = [(p-q)*profile["final_ns"] for _, _, p, q in states]
    return len(roots), stages, terminal


def maximum(network, rho):
    """Maximize base + rho * slope. Remember one complete maximizing path."""
    start, stages, terminal = network
    a, b = rho.numerator, rho.denominator
    current = [(0, 0, 0, (), ())]*start
    for size, edges in stages:
        best = [None]*size
        for src, dst, delta, exposure, token, kernel in edges:
            score, x, y, word, path = current[src]
            value = score+b*delta+a*exposure
            if best[dst] is None or value > best[dst][0]:
                best[dst] = value, x+delta, y+exposure, word+(token,), path+(kernel,)
        current = best
    return max((score+b*z+a*abs(z), x+z, y+abs(z), word, path)
               for (score, x, y, word, path), z in zip(current, terminal, strict=True))


def threshold(network, target):
    """Descend through finitely many exact intersections with the target."""
    nominal = maximum(network, Fraction(0))[0]
    if nominal >= target:
        return {"nominal": nominal, "radius": [0, 1]}
    rho = Fraction(1)
    while True:
        score, base, slope, word, path = maximum(network, rho)
        if score < target*rho.denominator:
            assert rho == 1
            return {"nominal": nominal, "radius": None}
        crossing = Fraction(target-base, slope)
        assert 0 < crossing <= rho
        if crossing == rho:
            return dict(nominal=nominal, radius=[rho.numerator, rho.denominator],
                        base=base, slope=slope, word=list(word), rival=list(path))
        rho = crossing


def evaluate(records, h, digest, target):
    layers, terminal, start = combine("axis", records, True)
    assert start == 0
    data, stats = compile_table(layers, terminal, start, h)
    assert stats["digest"] == digest
    dispatch = Dispatcher(data)
    result = {"digest": digest, "budget": target}
    for mode in ("entry", "block"):
        rows = []
        for j, record in enumerate(records):
            row = threshold(graph(dispatch, layers, record, mode), target)
            if "word" in row:
                replay(record, dispatch, mode, row, target)
            rows.append(row)
        assert max(r["nominal"] for r in rows) == stats["guarantee"]
        result[mode] = rows
    return result


def replay(record, dispatch, mode, witness, target):
    """Build one perturbed profile and re-optimize the witness independently."""
    a, b = witness["radius"]
    dispatch.reset()
    selected = [k for m in witness["word"] for k in dispatch.feed(m)]
    p = q = paid = 0
    best = {0: 0}
    steps = zip(record["rows"], witness["word"], selected, witness["rival"], strict=True)
    for row, token, left, right in steps:
        raw = row["cost"]+row["transpose"]

        def indices(entry, kernel):
            use = [kernel]
            if entry != int(kernel//9 != 0):
                use.append(27+entry)
            return use

        plus, minus = indices(p, left), indices(q, right)
        diff = [int(k in plus)-int(k in minus) for k in range(len(raw))]
        if mode == "block":
            delta = sum(t*d for t, d in zip(raw, diff, strict=True))
            diff = [(delta > 0)-(delta < 0)]*len(raw)
        prices = [t*(b+a*d) for t, d in zip(raw, diff, strict=True)]
        paid += sum(prices[k] for k in plus)
        alternatives = {}
        legal = set()
        for kernel, digits in enumerate(product(range(3), repeat=3)):
            if sum(1 << i for i, d in enumerate(digits) if d == 2) != token:
                continue
            legal.add(kernel)
            f = int(digits[-1] == 1)
            for entry, cost in best.items():
                total = cost+sum(prices[k] for k in indices(entry, kernel))
                alternatives[f] = min(alternatives.get(f, total), total)
        assert left in legal and right in legal
        best = alternatives
        p, q = int(left % 3 == 1), int(right % 3 == 1)
    final = record["final_ns"]*(b+a*(p-q))
    best_price = min(cost+f*final for f, cost in best.items())
    assert paid+p*final-best_price == target*b
    assert b*witness["base"]+a*witness["slope"] == target*b


def run():
    controllers = read(REPORT/"controllers/controllers.json")
    mixtures = read(REPORT/"mixtures/mixtures.json")["profiles"]
    result = {}
    for threads, last in ((1, 1), (2, 2)):
        prefix = f"axis-{threads}"
        records = [read(REPLAY/f"{prefix}-{k}.json") for k in (0, 1)]
        mixed = mixtures[prefix+"-kernel"]
        assert mixed["lower"] == mixed["upper"]
        for h in range(last+1):
            key = f"{prefix}-h{h}"
            row = evaluate(records, h, controllers[key]["digest"], mixed["upper"])
            result[key] = row
            for mode in ("entry", "block"):
                values = [Fraction(*r["radius"]) if r["radius"] else 2 for r in row[mode]]
                if mode == "entry":
                    entry = min(values)
                assert entry <= min(values)
                print(key, mode, *(f"{float(x)*100:.5f}%" if x <= 1 else ">100%"
                                   for x in values), "limiting", min(values), flush=True)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the price checks.")
    results = run()
    if sys.argv[1:]:
        assert results == read(Path(sys.argv[1]))
    else:
        Path("drift.json").write_text(json.dumps(results, indent=2)+"\n")
