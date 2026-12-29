"""Audit new image identities, planned and local routes and repeated times."""
from collections import defaultdict
import gzip
import json
from statistics import median

from layout_advice_test import ROOT
from layout_hand_rules import compare, programs
from layout_portable import greatest
from layout_lookahead import evaluate, offline
from layout_protect import study
from layout_query_check import requests
from layout_veto import replay


DATA = ROOT/"labeled"/"policies"
SAMPLE = DATA/"last"


def previous():
    source = json.loads((DATA.parent/"training.json").read_bytes())
    grouped = {label: [] for label in source["classes"].values()}
    for _, label, name in source["calibration"]:
        grouped[label].append(name)
    for split in ("work", "price", "protected", "fresh"):
        path = DATA/split
        rows = (json.loads((path/"fresh.json").read_bytes())["test"] if split == "fresh" else
                json.loads((path/"heldout.json").read_bytes()))
        for _, label, name in rows:
            grouped[label].append(name)
    assert len(grouped) == 10 and all(len(set(v)) == 810 for v in grouped.values())
    earlier = {name for _, _, name in source["calibration"]}
    earlier.update(name for name, _ in source["validation"])
    earlier.update(name for group in grouped.values() for name in group)
    return grouped, earlier


def coverage():
    # Separate the cost of the issued mask from the choice of path.
    for key in ("hand", "extra"):
        invalid = higher = largest = 0
        for g, blobs in programs():
            t = greatest(g)[0]
            outside = increases = False
            for votes in (a+32*b+64*c for a in range(2) for b in range(2) for c in range(2)):
                word = replay(blobs[key], votes)[0]
                ref = replay(blobs["fixed"], votes)[0]
                state = 0
                for m in word:
                    if m not in t.menu(state):
                        outside = True
                        break
                    _, state = t.issue(state, m)
                loss = offline(*g, word)[0]-offline(*g, ref)[0]
                increases |= loss > 0
                largest = max(largest, loss)
            invalid += outside
            higher += increases
        print("last coverage", key, invalid, higher, largest)
        if key == "hand":
            assert invalid == higher == largest == 0


def check():
    compare()
    coverage()
    game, blobs = list(programs())[-1]
    _, _, study_data = study(2)
    blobs["continued"] = study_data["feedback_protected"]
    assert {k: v.hex() for k, v in blobs.items()} == json.loads((SAMPLE/"tables.json").read_bytes())
    grouped, earlier = previous()
    observed = defaultdict(list)
    names = set()
    order = []
    with gzip.open(SAMPLE/"final.jsonl.gz") as stream:
        for record in stream:
            name, y, rank, methods = json.loads(record)
            assert rank > 810 and name not in earlier and name not in names
            names.add(name)
            grouped[y].append(name)
            order.append((name, y, rank))
            assert set(methods) == {*blobs, "fp32"}
            for k, (votes, tests, prediction, price, optimum, ns) in methods.items():
                assert 0 <= votes <= tests < 2048 and not (votes & ~tests)
                assert 0 <= prediction < 1000 and len(ns) == 3 and min(ns) > 0
                if k == "fp32":
                    masks = [0]*12
                    assert votes == tests == 0
                else:
                    masks, path = replay(blobs[k], votes)
                    assert tests == requests(blobs[k], votes)
                    assert price == evaluate(*game, masks, path)
                assert price >= optimum == offline(*game, masks)[0]
                if k in ("fp32", "fixed", "once", "continued"):
                    assert price == optimum
                observed[k].append(dict(top=prediction, correct=y == prediction, masks=masks,
                                        price=price, excess=price-optimum, times=ns, ns=median(ns)))
            fixed = observed["fixed"][-1]
            once = observed["once"][-1]
            continued = observed["continued"][-1]
            assert max(once["price"], continued["price"]) <= fixed["price"]
            assert fixed["masks"][:6] == once["masks"][:6] == continued["masks"][:6]
            assert once["masks"][6] == continued["masks"][6]
            assert not any(once["masks"][7:])
            if not once["masks"][6]:
                assert len({r["top"] for r in (fixed, once, continued)}) == 1
    assert len(names) == 9469-8100
    for v in grouped.values():
        v.sort()
    assert all(grouped[y][rank-1] == name for name, y, rank in order)
    print("last sample", len(names), sorted(len(x)-810 for x in grouped.values()))

    for key, rows in observed.items():
        pairs = list(zip(observed["fixed"], rows, strict=True))
        print("last summary", key, "correct", sum(x["correct"] for x in rows),
              "different", sum(a["top"] != b["top"] for a, b in pairs),
              "old-only", sum(a["correct"] and not b["correct"] for a, b in pairs),
              "new-only", sum(b["correct"] and not a["correct"] for a, b in pairs),
              "ms", round(median(x["ns"] for x in rows)/1e6, 4),
              "ratio", round(median(a["ns"]/b["ns"] for a, b in pairs), 5),
              "rounds", [round(median(a["times"][i]/b["times"][i] for a, b in pairs), 5)
                         for i in range(3)],
              "above", sum(x["excess"] > 0 for x in rows),
              "higher", sum(a["price"] < b["price"] for a, b in pairs))
    for k, other in (("fixed", "simple"), ("once", "hand"), ("hand", "extra"),
                     ("once", "continued")):
        pairs = list(zip(observed[k], observed[other], strict=True))
        print("last pair", k, other, "masks", sum(a["masks"] != b["masks"] for a, b in pairs),
              "top", sum(a["top"] != b["top"] for a, b in pairs),
              "median", round(median(a["ns"]/b["ns"] for a, b in pairs), 5))


if __name__ == "__main__":
    check()
