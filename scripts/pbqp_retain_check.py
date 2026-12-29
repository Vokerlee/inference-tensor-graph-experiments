"""Audit minimum-change claims on frozen inputs using only saved cost records."""
from collections import Counter
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-pbqp-export/compact")


def inspect(name, cohort):
    parent = ROOT/name
    old = json.loads((parent/f"export-{cohort}.json").read_bytes())
    pair = old["records"]["pair"]
    run = json.loads((parent/f"retain-{cohort}.json").read_bytes())
    assert run["name"] == name and run["cohort"] == cohort
    assert old["train"] == run["train"] and len(run["layers"]) == 33
    hist = Counter()
    shared = exact = affected = 0
    for layer, previous in zip(run["layers"], pair["layers"], strict=True):
        assert len(layer["values"]) == 64
        if layer["sha256"] == previous["digest"]:
            shared += 1
            for (u, c, *_), d, p, a in zip(layer["values"], previous["offset"],
                                           previous["cost"], previous["optimum"], strict=True):
                assert u == d+p and c == d+a
        for u, c, lo, hi, taps in layer["values"]:
            assert lo <= c <= hi <= u and 0 <= taps <= 9
            assert 100*(hi-lo) <= max(0, lo)
            cutoff = u-max(0, u)//101
            assert (100*(u-c) > max(0, c)) == (taps > 0) == (hi < cutoff)
            if not taps:
                assert u == hi and lo >= cutoff
            hist[taps] += 1
            exact += u > c
        affected += any(x[-1] for x in layer["values"])
    print("minimum", name, cohort, "exact", exact, "one percent", 2112-hist[0],
          "layers", affected, "tap counts", sorted(hist.items()), "matched tables", shared,
          "export", pair["file"] == run["file"], "assignments", pair["assignments"] == run["assignments"])
    if "example" in run:
        index = run["example"]
        assert name == "taef1" and cohort == 0
        assert index == next(j for j, layer in enumerate(run["layers"])
                             if any(x[4] for x in layer["values"]))
        answers = json.loads((parent/"answer.json").read_bytes())
        for i, (row, answer) in enumerate(zip(run["layers"][index]["values"], answers, strict=True)):
            u, c, lo, hi, taps = row
            assert (u, lo, hi) == tuple(answer[k] for k in ("incumbent_units", "lower_units",
                                                           "selected_units"))
            assert answer["replaced"] is (taps > 0)
            if taps:
                print("witness", index, i, u, c, lo, hi, taps, "threshold", answer["threshold_units"])
    return exact, 2112-hist[0], affected


def check():
    counts = [inspect(name, fit) for name in ("taesd3", "taef1") for fit in (0, 1)]
    print("changes", [sum(group) for group in zip(*counts, strict=True)])


if __name__ == "__main__":
    check()
