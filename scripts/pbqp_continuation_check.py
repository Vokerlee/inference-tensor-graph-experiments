"""Reprice interrupted and uninterrupted runs from per-graph records."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry")
FOLDER = ROOT/"races"/"schedules"/"ownership"


def compare(rows, left, right, field=0):
    def total(row, method):
        return sum(values[field] for values in row[method])

    ratios = [total(r, left)/total(r, right) for r in rows]
    print(left, "/", right, ("native" if field else "search"),
          "min median max", *(round(x, 4) for x in (min(ratios), median(ratios), max(ratios))),
          "smaller", sum(x < 1 for x in ratios), "of", len(rows))


def audit(model):
    record = json.loads((FOLDER/model/f"{model}.json").read_bytes())
    original = json.loads((ROOT/"races"/model/"race.json").read_bytes())
    rows, = original["records"]
    schedule = FOLDER/"owner-4.json"
    assert record["model"] == model and record["sample"] == original["sample"]
    assert record["schedule"] == sha256(schedule.read_bytes()).hexdigest()
    lanes = json.loads(schedule.read_bytes())["lanes"]
    ids = list(dict.fromkeys(j for lane in lanes for j, _ in lane))
    assert record["ids"] == dict(volume=[], fixed=[0, 17, 20], pinned=ids)
    print(model, "extra orders", ids)
    frame_size = set()
    for part, count, names in (
        ("single", 11, ("recursive", "stack", "sliced", "rotating",
                        "lazy_stack", "lazy_sliced", "lazy_rotating")),
        ("teams", 21, ("fixed", "volume", "pinned", "lazy_fixed", "lazy_pinned", "lazy_volume"))
    ):
        trials = record[part]
        assert len(trials) == count
        for trial in trials:
            assert set(trial) == set(names)
            for key, observations in trial.items():
                group = key.removeprefix("lazy_") if part == "teams" else "pinned"
                assert len(observations) == 33
                for i, (search, native, winner, calls, size, *visits) in enumerate(observations):
                    frame_size.add(size)
                    assert 0 < search <= native and 0 <= winner < len(visits)
                    costs = [rows["volume"][i]]+[rows["counts"][j][i] for j in record["ids"][group]]
                    assert all(0 <= n <= m for n, m in zip(visits, costs, strict=True))
                    assert visits[winner] == costs[winner]
                    if part == "single":
                        assert visits == costs
                        if key.endswith(("rotating", "sliced")):
                            assert calls == sum((n+127)//128 for n in costs)
                    if group == "pinned" and part == "teams":
                        # Check each observed (possibly cancelled) worker prefix.
                        for lane in lanes:
                            amount = sum(visits[1+ids.index(j)] for j in {a for a, _ in lane})
                            for j, length in lane:
                                visits[1+ids.index(j)] -= min(amount, length)
                                amount = max(0, amount-length)
                            assert amount == 0
                        assert visits[1:] == [0]*len(ids)
        for key in names:
            totals = [sum(obs[0] for obs in r[key]) for r in trials]
            print(key, "median ms", round(median(totals)/1e6, 4))
    assert len(frame_size) == 1
    print("bytes of mutable state", frame_size.pop())
    for a, b in (("stack", "recursive"), ("lazy_stack", "recursive"),
                 ("lazy_sliced", "lazy_stack"), ("lazy_rotating", "lazy_sliced"),
                 ("rotating", "lazy_rotating"), ("lazy_rotating", "recursive")):
        compare(record["single"], a, b)
    for a, b in (("pinned", "lazy_pinned"), ("lazy_pinned", "lazy_fixed"),
                 ("lazy_pinned", "lazy_volume")):
        for index in (0, 1):
            compare(record["teams"], a, b, index)


if __name__ == "__main__":
    for name in ("taesd3", "taef1"):
        audit(name)
