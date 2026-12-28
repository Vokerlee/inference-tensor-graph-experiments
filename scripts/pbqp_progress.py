"""Replay certificates for the attainable reduction in layer cost.

A checkpoint contains only a valid lower bound, a feasible cost and
expansions to date. Final optima decode the stored differences, validate
the decisions and bound the cost of a clairvoyant schedule. Allocation
itself only uses checkpoints already purchased by the policy.
"""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys


SOURCE = Path("reports/statistics/2026-12-28-pbqp-export/discovery")
QUOTAS = (256, 1024, 4096, 16384, 50000000)
TARGETS = (50, 90, 99, 100)


@dataclass(frozen=True)
class Point:
    work: int
    upper: int
    lower: int

    def residual(self, baseline, percent):
        """Nonpositive iff B-U is at least percent/100 times B-L."""
        return percent*(baseline-self.lower) - 100*(baseline-self.upper)

    @property
    def width(self):
        return self.upper-self.lower


def decode(layer, method):
    curves = []
    for i, opt in enumerate(layer["optimum"]):
        row = []
        for quota in QUOTAS:
            entry = layer["tests"][method][str(quota)]
            upper = opt+entry["gap"][i]
            row.append(Point(entry["nodes"][i], upper, upper-entry["uncertainty"][i]))
        for prev, point in zip(row, row[1:]):
            assert prev.lower <= point.lower <= opt <= point.upper <= prev.upper
            assert prev.work <= point.work
        assert row[-1].lower == row[-1].upper == opt
        assert row[0].upper <= layer["pair"][i] <= 0
        curves.append(row)
    assert len(curves) == 64
    return curves


def solve(baseline, percent, policy, observe):
    """Advance up to four rows per round, with no future values visible."""
    index = [0]*len(baseline)
    visible = [observe(i, 0) for i in range(len(baseline))]
    rounds = 0
    while True:
        debt = [x.residual(b, percent) for b, x in zip(baseline, visible, strict=True)]
        if (max(debt) if policy == "each" else sum(debt)) <= 0:
            return visible, rounds
        active = [i for i, x in enumerate(visible) if x.width]
        if policy == "each":
            chosen = [i for i in active if debt[i] > 0]
        elif policy == "uniform":
            chosen = active
        elif policy == "width":
            chosen = sorted(active, key=lambda i: -visible[i].width)[:4]
        elif policy == "density":
            chosen = sorted(active, key=lambda i: -Fraction(
                visible[i].width, QUOTAS[index[i]+1]-QUOTAS[index[i]]))[:4]
        else:
            raise ValueError(policy)
        assert chosen
        for i in chosen:
            index[i] += 1
            visible[i] = observe(i, index[i])
        rounds += 1


def floor_work(curves, baseline, percent):
    """Fractional covering relaxation per checkpoint, with exact future data.

    Any final policy that passes a checkpoint on some rows must remove
    the uniform residual at that checkpoint using those rows alone.
    Give each advanced row its full eventual relief at just the cost
    of the next checkpoint. Sum the independently necessary payments.
    """
    work = sum(row[0].work for row in curves)
    for k in range(len(QUOTAS)-1):
        need = 0
        items = []
        for b, row in zip(baseline, curves, strict=True):
            remaining = row[k].residual(b, percent)
            need += remaining
            relief = remaining-row[-1].residual(b, percent)
            if relief:
                items.append((row[k+1].work-row[k].work, relief))
        if need <= 0:
            break
        for price, relief in sorted(items, key=lambda x: Fraction(*x)):
            buy = min(need, relief)
            work += (price*buy+relief-1)//relief
            need -= buy
            if not need:
                break
        assert need == 0
    return work


def replay(layers, method, reference, percent):
    totals = dict(complete=0, floor=0)
    controls = {key: dict(work=0, loss=0, unresolved=0, rounds=0)
                for key in ("each", "uniform", "width", "density")}
    possible = 0
    for layer in layers:
        curves = decode(layer, method)
        baseline = layer["pair"] if reference == "pair" else [0]*len(curves)
        best = sum(x[-1].upper for x in curves)
        gain = sum(baseline)-best
        possible += gain
        lb = floor_work(curves, baseline, percent)
        total = sum(x[-1].work for x in curves)
        totals["floor"] += lb
        totals["complete"] += total
        for name, result in controls.items():
            stop, rounds = solve(baseline, percent, name, lambda i, j: curves[i][j])
            loss = sum(x.upper for x in stop)-best
            work = sum(x.work for x in stop)
            assert lb <= work <= total
            assert 0 <= 100*loss <= (100-percent)*gain
            result["work"] += work
            result["loss"] += loss
            result["unresolved"] += sum(bool(x.width) for x in stop)
            result["rounds"] += rounds
    assert len(layers) == 33 and possible > 0
    return dict(reference=reference, method=method, percent=percent,
                possible=possible, **totals, **controls)


def study():
    records = {}
    for path in sorted(SOURCE.glob("*/fit-*.json")):
        name = path.parent.name+"/"+path.stem
        raw = path.read_bytes()
        layers = json.loads(raw)["layers"]
        rows = [replay(layers, method, ref, p)
                for method in ("ordered", "plain")
                for ref in ("first", "pair") for p in TARGETS]
        records[name] = dict(digest=sha256(raw).hexdigest(), results=rows)
        for row in rows[:8]:
            ratios = [row["floor"]]+[row[k]["work"] for k in
                                      ("each", "uniform", "width", "density")]
            print(name, row["reference"], row["percent"],
                  *(round(x/row["complete"], 4) for x in ratios),
                  "loss", round(row["density"]["loss"]/row["possible"], 6))
    assert len(records) == 4
    return dict(quotas=QUOTAS, records=records)


if __name__ == "__main__":
    result = json.dumps(study(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == result
    else:
        Path("progress.json").write_text(result)
