"""Which filter decisions can be reused after fitting on another host?"""

from itertools import permutations
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-pbqp-export/compact")


def compare(name, cohort):
    d = ROOT/name
    source = json.loads((d/f"export-{cohort}.json").read_bytes())
    pair = source["records"]["pair"]
    fits = []
    for prefix in ("retain", "repeat"):
        row = json.loads((d/f"{prefix}-{cohort}.json").read_bytes())
        assert row["name"] == name and row["cohort"] == cohort
        assert row["train"] == source["train"]
        fits.append(row)
    samples = [pair, *fits]
    assert all(len(s["layers"]) == 33 for s in samples)
    assert all(len(s[k]) == 64 for s in samples for k in ("assignments", "file"))
    digests, flags = [], set()
    for i, orig in enumerate(pair["layers"]):
        assert len(orig["offset"]) == 64
        digests.append(orig["digest"])
        rows = zip(orig["offset"], orig["cost"], orig["optimum"], strict=True)
        for j, (base, u, c) in enumerate(rows):
            assert c <= u
            if 100*(u-c) > max(0, base+c):
                flags.add((i, j))
    versions = [(digests, flags)]
    for row in fits:
        digests, flags = [], set()
        for i, layer in enumerate(row["layers"]):
            digests.append(layer["sha256"])
            assert len(layer["values"]) == 64
            for j, (u, c, lo, hi, taps) in enumerate(layer["values"]):
                assert lo <= c <= hi <= u and 0 <= taps <= 9
                assert 100*(hi-lo) <= max(0, lo)
                threshold = u-max(0, u)//101
                assert (100*(u-c) > max(0, c)) == (taps > 0) == (hi < threshold)
                if taps:
                    flags.add((i, j))
                else:
                    assert u == hi
        versions.append((digests, flags))

    for a, b in ((0, 1), (0, 2), (1, 2)):
        shared = sum(x == y for x, y in zip(versions[a][0], versions[b][0], strict=True))
        print("recapture", name, cohort, a, b, "tables", shared,
              "assignment", samples[a]["assignments"] == samples[b]["assignments"],
              "file", samples[a]["file"] == samples[b]["file"])
    return [{(name, cohort, i, j) for i, j in f} for _, f in versions]


def check():
    runs = [compare(name, cohort) for name in ("taesd3", "taef1") for cohort in (0, 1)]
    union = [set().union(*v) for v in zip(*runs, strict=True)]
    print("affected", [len(v) for v in union], "common", len(set.intersection(*union)),
          "any", len(set.union(*union)))
    for i, j in permutations(range(3), 2):
        a, b = union[i], union[j]
        print("reuse", i, j, "hits", len(a & b), "missed", len(b-a), "unneeded", len(a-b))
    for k in range(3):
        assigned = set.union(*(u for i, u in enumerate(union) if i != k))
        print("omit capture", k, "reserved", len(assigned), "missed", len(union[k]-assigned))


if __name__ == "__main__":
    check()
