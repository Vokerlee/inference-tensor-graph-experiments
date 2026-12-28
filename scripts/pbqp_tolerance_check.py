"""Verify integer loss certificates and paired time comparisons on fixed layers."""

import json
from pathlib import Path
from statistics import median


ROOT = Path("reports/statistics/2026-12-28-pbqp-export/tolerance")
SOLVERS = ("exact", "pair", "r0", "r1000", "r100", "r20", "r10")


def check(path):
    data = json.loads(path.read_bytes())
    rows = data["layers"]
    assert len(rows) == 33 and len(data["images"]) == 8
    totals = {key: [0]*12 for key in SOLVERS}
    for layer in rows:
        assert len(layer["timings"]) == 12
        for index, trial in enumerate(layer["timings"]):
            assert set(trial) == set(SOLVERS) and min(trial.values()) > 0
            for key, ns in trial.items():
                totals[key][index] += ns
    print(data["name"], path.stem, "ms control", *(round(median(totals[k])/1e6, 2)
                                                   for k in ("pair", "exact", "r0")))
    bare = [(x-c, d+c) for layer in rows
            for x, c, d in zip(layer["pair"], layer["optimum"], layer["offset"], strict=True)]
    assert all(denominator > 0 for _, denominator in bare)
    print("uncertified pair", sum(delta > 0 for delta, _ in bare), "over 0.1%, 1%, 5%",
          *(sum(scale*delta > denominator for delta, denominator in bare)
            for scale in (1000, 100, 20)),
          "worst ppm", round(max(1e6*delta/denominator for delta, denominator in bare), 2))
    for name in SOLVERS[2:]:
        r = int(name[1:])
        work = complete = difference = total = errors = tiny = 0
        worst = 0
        for row in rows:
            entry = row["tests"][name]
            assert len(entry["loss"]) == 64
            for i, gap in enumerate(entry["loss"]):
                opt = row["optimum"][i]
                shifted = row["offset"][i]+opt
                assert gap >= 0 and opt+gap <= row["pair"][i] <= 0
                assert 0 <= entry["last"][i] <= entry["work"][i]
                if r:
                    assert r*gap <= max(0, shifted)
                else:
                    assert gap == 0
                tiny += int(shifted <= 0)
                work += entry["work"][i]
                complete += row["tests"]["r0"]["work"][i]
                difference += gap
                errors += int(gap != 0)
                total += shifted
                worst = max(worst, gap/max(1, shifted))
        assert total > 0
        summary = []
        for control in ("r0", "exact", "pair"):
            ratios = [a/b for a, b in zip(totals[control], totals[name], strict=True)]
            summary.append((round(median(ratios), 4), sum(v > 1 for v in ratios)))
        print(name, "work", round(work/complete, 5), "miss", errors,
              "loss_ppm", round(1e6*difference/total, 3), "max_ppm", round(1e6*worst, 2),
              "nonpos", tiny, "ratios", *summary)
    return set(data["images"])


if __name__ == "__main__":
    for model in ("taesd3", "taef1"):
        a, b = [check(ROOT/model/f"fit-{i}.json") for i in (0, 1)]
        assert len(a) == len(b) == 8 and a.isdisjoint(b)
