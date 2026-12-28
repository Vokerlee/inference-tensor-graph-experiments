"""Evaluate frozen PBQP schedules on another decoder calibration, without timing."""

from array import array
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys

from pbqp_frame_check import frames
from pbqp_tape_check import load


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races")


def read(path):
    return json.loads((ROOT / path).read_text())


def dedicated(rows, n):
    """Minimize training misses. Break ties by the increasing order indices."""
    left = [counts for counts, v in rows if v > 2 * min(counts)]
    bits = [sum(1 << i for i, row in enumerate(left) if row[j] > 2 * min(row))
            for j in range(32)]
    initial = (1 << len(left)) - 1
    best, choice = len(left) + 1, None
    for indices in combinations(range(32), n):
        misses = initial
        for j in indices:
            misses &= bits[j]
        if misses.bit_count() < best:
            best, choice = misses.bit_count(), indices
            if not best:
                break
    return choice, best


def fallback():
    schedule = read("fallback/frames.json")
    assert schedule["workers"] == schedule["frame"] == 8
    stamps = [array("I") for _ in range(32)]
    start = 0
    for end, amounts in schedule["batches"]:
        for f, counts in enumerate(frames(end - start, amounts), start):
            # Migrating orders run in round order, even across a lane boundary.
            pos = 0
            for j, count in enumerate(counts):
                offsets = sorted(i % 8 for i in range(pos, pos + count))
                assert len(set(offsets)) == count
                stamps[j].extend(8 * f + t + 1 for t in offsets)
                pos += count
            assert pos <= 56
        start = end
    assert min(map(len, stamps)) >= start

    def first(w, v):
        def finish(j, need):
            if need <= len(stamps[j]):
                return stamps[j][need - 1]
            return 8 * (start + need - len(stamps[j]) - 1) + j % 8 + 1
        return min(v, min(finish(j, x) for j, x in enumerate(w)))

    return first


def policies(train):
    lanes = next(r["lanes"] for r in read("cutoffs/resident.json") if "lanes" in r)
    jumps = read("cutoffs/restarts.json")["6"]["jobs"]
    steps = []
    progress = [0] * 32
    for a, b, j in sorted(span for lane in lanes for span in lane):
        steps.append((a, b, j, progress[j]))
        progress[j] += b - a

    def resume(w, v):
        for a, b, j, done in steps:
            if a >= v:
                break
            if 0 < w[j] - done <= b - a:
                v = min(v, a + w[j] - done)
        return v

    def restart(w, v):
        return min([v] + [a + w[j] for a, j, length in jumps if w[j] <= length])

    def cyclic(w, k):
        return min((32 * (x - 1) + j) // k + 1 for j, x in enumerate(w))

    rules = {"volume": lambda w, v: v, "resume5": resume, "restart6": restart,
             "fallback8": fallback(), "plain8": lambda w, v: cyclic(w, 8)}
    for workers in (5, 6, 8):
        picked, misses = dedicated(train, workers - 1)
        print("training", workers, "including volume", picked, "misses", misses)
        rules[f"static{workers}"] = lambda w, v, p=picked: min(v, min(w[j] for j in p))
        rules[f"cyclic{workers}"] = lambda w, v, k=workers-1: min(v, cyclic(w, k))
    for name in ("resume5", "restart6", "fallback8"):
        assert all(rules[name](w, v) <= 2 * min(w) for w, v in train)
    return rules


def transfer(path):
    rules = policies(list(load().values()))
    data = json.loads(path.read_text())
    reference = read("taef1/races.json")
    assert data["library"] == reference["library"] and len(data["library"]) == 32
    assert data["tables"] != reference["source"]["current"]["tables"]
    assert len(set(data["inputs"])) == 8 and len(data["current"]) == 33
    rows = []
    for layer in data["current"]:
        assert len(layer["volume"]) == 64 and len(layer["counts"]) == 32
        assert all(len(s) == 64 for s in layer["counts"])
        for i, v in enumerate(layer["volume"]):
            w = [s[i] for s in layer["counts"]]
            assert all(type(x) is int and x > 0 for x in w + [v])
            rows.append((w, v))
    base = [min(w) for w, _ in rows]
    print("graphs", len(rows), "oracle rounds", sum(base))
    print("policy misses rescued new_misses total_rounds worst_ratio index")
    for name, run in rules.items():
        times = [run(w, v) for w, v in rows]
        ratios = [Fraction(t, m) for t, m in zip(times, base)]
        worst = max(ratios)
        saved = sum(r <= 2 and v > 2*m for r, m, (_, v) in zip(ratios, base, rows))
        lost = sum(r > 2 and v <= 2*m for r, m, (_, v) in zip(ratios, base, rows))
        if name != "plain8":
            assert lost == 0
        if name in {"fallback8", "plain8"}:
            assert worst <= (8 if name == "fallback8" else 4)
        print(name, sum(r > 2 for r in ratios), saved, lost, sum(times),
              str(worst), ratios.index(worst))


if __name__ == "__main__":
    transfer(Path(sys.argv[1]))
