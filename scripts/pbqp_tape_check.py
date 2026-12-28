"""Independently verify schedules and capacity witnesses using integer replay."""

from fractions import Fraction
import json
from pathlib import Path
import sys


def load():
    root = Path("reports/statistics/2026-12-28-pbqp-geometry/races")
    cases = {}
    library = None
    for model in ("taesd3", "taef1"):
        record = json.loads((root / model / "races.json").read_text())
        if library is not None:
            assert library == record["library"]
        library = record["library"]
        for layer, batch in enumerate(record["current"]):
            for channel, vol in enumerate(batch["volume"]):
                work = [order[channel] for order in batch["counts"]]
                assert len(work) == 32 and min(work) >= 1
                cases[f"{model}/{64*layer+channel}"] = (work, vol)
    return cases


def charge(rows, proof, mode, target):
    cut = proof["cut"]
    scale = proof["scale"]
    assert cut > 0 and scale > 0
    charges = [[] for _ in range(33)]
    for graph, weight in proof["weights"].items():
        costs, volume = rows[graph]
        deadline = 2*min(costs)
        assert type(weight) is int and weight > 0
        if mode == "certificate":
            assert volume > deadline
        if mode == "free":
            costs = costs + [volume]
        for j, cost in enumerate(costs):
            if cost <= deadline:
                threshold = max(0, cost - max(0, deadline-cut))
                charges[j].append((threshold, weight))
    for group in charges:
        through = 0
        for count, weight in sorted(group):
            through += weight
            assert through <= count*scale
    total = sum(proof["weights"].values())
    bound = (total+cut*scale-1)//(cut*scale)
    assert bound == target
    print(mode, "minimum service", str(Fraction(total, scale)), "by", cut,
          "lanes >=", bound)



def check(rows, result):
    assert len(rows) == result["graphs"]
    assert sum(v > 2*min(w) for w, v in rows.values()) == result["exceptions"]
    charge(rows, result["certificate"], "certificate", result["lower"])
    for mode in ("fixed", "free"):
        charge(rows, result[mode], mode, result[mode]["lanes"])
    assert result["free"]["lanes"] <= result["backups"] + 1

    segments = []
    assert len(result["tapes"]) == result["backups"]
    for lane in result["tapes"]:
        free = 0
        for start, end, j in lane:
            assert all(type(n) is int for n in (start, end, j))
            assert free <= start < end and 0 <= j < 32
            free = end
            segments.append((start, end, j))

    last = [0]*32
    work = [0]*32
    prefix = []
    for start, end, j in sorted(segments):
        assert last[j] <= start
        last[j] = end
        prefix.append((start, end, j, work[j]))
        work[j] += end-start
    improved = 0
    worst = Fraction()
    for graph, (costs, volume) in rows.items():
        first = volume
        for start, end, j, before in prefix:
            if start >= first:
                break
            left = costs[j]-before
            if 0 < left <= end-start:
                first = min(first, start+left)
        assert first <= 2*min(costs), graph
        worst = max(worst, Fraction(first, min(costs)))
        improved += first < volume
    return dict(first_proof_improved=improved, worst=str(worst),
                orders=sum(v > 0 for v in work), segments=len(prefix))


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    rows = load()
    assert len(rows) == 4224 and set(data) == {"taesd3", "taef1", "combined"}
    for label, item in data.items():
        selected = {k: v for k, v in rows.items() if label == "combined" or k.startswith(label+"/")}
        print(label, check(selected, item))
