"""What can fixed order portfolios guarantee on every archived PBQP graph?

A library slot denotes one complete search order. Solve set cover exactly
at rational slowdown thresholds. Store explicit portfolios and contrary
graph sets so lower and upper bounds can be checked without the optimizer.
"""

from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import cache
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races")


def bits(mask):
    while mask:
        pivot = mask & -mask
        yield pivot.bit_length()-1
        mask ^= pivot


def minimum_cover(rows):
    """Choose one column hitting the most constrained uncovered row."""
    ordered = sorted(set(rows), key=lambda x: (x.bit_count(), x))
    kept = []
    for r in ordered:
        if not any(r & q == q for q in kept):
            kept.append(r)
    cleared = [0]*32
    for i, mask in enumerate(kept):
        for j in bits(mask):
            cleared[j] |= 1 << i

    @cache
    def solve(todo):
        if not todo:
            return ()
        if solve.cache_info().currsize > 200000:
            raise RuntimeError("cover state limit")
        row = kept[(todo & -todo).bit_length()-1]
        if not row:
            return (None,)*33
        options = sorted(bits(row), key=lambda k: (todo & cleared[k]).bit_count(), reverse=True)
        options_tried = []
        picked = None
        for slot in options:
            child = todo & ~cleared[slot]
            if any(child | seen == child for seen in options_tried):
                continue
            candidate = (slot,)+solve(child)
            if picked is None or len(candidate) < len(picked):
                picked = candidate
            options_tried.append(child)
        return picked

    result = solve((1 << len(kept))-1)
    solve.cache_clear()
    return tuple(sorted(result)) if None not in result else result


def make_graphs(records):
    rows = [r for part in records["current"] for r in zip(*part["counts"], strict=True)]
    assert len(rows) == 2112 and all(len(r) == 32 and min(r) > 0 for r in rows)
    minima = [min(r) for r in rows]
    return rows, minima


def study(records, protected=False):
    rows, minima = make_graphs(records)
    volume = [x for part in records["current"] for x in part["volume"]]
    levels = {Fraction(x, base) for row, base in zip(rows, minima) for x in row}
    adaptive = [Fraction(x, b) for x, b in zip(volume, minima)]
    thresholds = sorted(levels.union(adaptive) if protected else levels)
    ordered = [[(bisect_left(thresholds, Fraction(x, best)), 1 << j)
                for j, x in enumerate(r)] for r, best in zip(rows, minima)]

    cutoff = [bisect_left(thresholds, t) for t in adaptive]

    def masks(pos):
        return {g: sum(bit for rank, bit in row if rank <= pos)
                for g, row in enumerate(ordered) if not protected or cutoff[g] > pos}

    @cache
    def solve(pos):
        return minimum_cover(masks(pos).values())

    def obstruction(pos, slots):
        # A small subset of rows suffices to refute every portfolio.
        table = masks(pos)
        reduced = {}
        for i in sorted(table, key=lambda g: table[g].bit_count()):
            mask = table[i]
            if any(mask & m == m for m in reduced):
                continue
            reduced[mask] = i
        rest = list(reduced)
        assert len(minimum_cover(rest)) > slots
        for m in reversed(list(rest)):
            test = [r for r in rest if r != m]
            if len(minimum_cover(test)) > slots:
                rest = test
        return [reduced[m] for m in rest]

    def metrics(choices):
        ratios = [Fraction(x, m) for x, m in zip(choices, minima)]
        worst = max(ratios)
        return dict(total=sum(choices), worst=str(worst), at=ratios.index(worst),
                    above_two=sum(q > 2 for q in ratios))

    def cover(slots, pos, orders):
        counts = [min([row[i] for i in orders]+([volume[g]] if protected else []))
                  for g, row in enumerate(rows)]
        return dict(portfolio=orders, **metrics(counts), contrary=obstruction(pos, slots))

    result = dict(factors={}, slots={}, controls={})
    for factor in (1, 2, 4):
        pos = bisect_right(thresholds, factor)-1
        orders = solve(pos)
        result["factors"][factor] = cover(len(orders)-1, pos, orders)
    for slots in ((0, 1, 3, 7, 15, 31) if protected else (1, 2, 4, 8, 16, 32)):
        lo, hi = -1, len(thresholds)-1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if len(solve(mid)) <= slots:
                hi = mid
            else:
                lo = mid
        row = cover(slots, lo, solve(hi))
        assert Fraction(row["worst"]) == thresholds[hi]
        result["slots"][slots] = row
    if protected:
        result.pop("controls")
        solve.cache_clear()
        return result
    for count, fixed in records["fixed"].items():
        control = metrics([min(row[i] for i in fixed) for row in rows])
        assert control["total"] == records["summary"][count]["total"]
        result["controls"][count] = dict(portfolio=fixed, **control)
    for key in ("volume", "hint"):
        values = [v for layer in records["current"] for v in layer[key]]
        if key == "hint":
            values = [r[k] for r, k in zip(rows, values, strict=True)]
        result["controls"][key] = metrics(values)
    solve.cache_clear()
    return result


def transfer(data, fixed, protected):
    rows, minima = make_graphs(data)
    volume = [x for part in data["current"] for x in part["volume"]]
    values = [min([r[k] for k in fixed]+([volume[g]] if protected else []))
              for g, r in enumerate(rows)]
    ratios = [Fraction(x, y) for x, y in zip(values, minima)]
    return dict(total=sum(values), worst=str(max(ratios)), above_two=sum(q > 2 for q in ratios))


if __name__ == "__main__":
    report = {}
    records = {m: json.loads((ROOT/m/"races.json").read_bytes()) for m in ("taesd3", "taef1")}
    for model, record in records.items():
        for protected in (False, True):
            data = study(record, protected)
            key = model+("-volume" if protected else "")
            report[key] = data
            for group, results in data.items():
                for case, values in results.items():
                    print(key, group, case, len(values.get("portfolio", [])),
                          round(float(Fraction(values["worst"])), 3),
                          values["total"], values["above_two"], len(values.get("contrary", [])),
                          flush=True)
            fixed = data["slots"][3 if protected else 4]["portfolio"]
            other = next(x for x in records if x != model)
            outcomes = transfer(records[other], fixed, protected)
            print(key, "transfer to", other, round(float(Fraction(outcomes["worst"])), 3), outcomes)
            data["transfer"] = dict(target=other, **outcomes)
    Path("covers.json").write_text(json.dumps(report, indent=2)+"\n")
