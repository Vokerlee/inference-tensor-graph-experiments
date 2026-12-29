"""Audit live decisions and setup charges using archived inputs only."""
from collections import Counter
import gzip
import json
from statistics import median

from layout_advice_test import ROOT
from layout_greedy_check import audit as check_greedy
from layout_guard_check import TARGETS
from layout_lookahead import evaluate, offline
from layout_onboard import prepare
from layout_reactive import cheapest_reference, shared
from layout_veto import replay


DATA = ROOT/"labeled"/"policies"
FRESH = DATA/"fresh"


def validate(data):
    source = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    assert data["sha256"] == source["sha256"] and source["classes"] == TARGETS
    assert data["calibration"] == source["calibration"]
    used = {name for _, _, name in source["calibration"]}
    used.update(name for name, _ in source["validation"])
    for split in ("work", "price", "protected"):
        old = json.loads((DATA/split/"heldout.json").read_bytes())
        used.update(name for _, _, name in old)
    test = data["test"]
    assert len(test) == len({name for _, _, name in test}) == 1000
    assert set(name for _, _, name in test).isdisjoint(used)
    assert Counter(y for _, y, _ in test) == {v: 100 for v in TARGETS.values()}
    for _, label, name in test:
        if not name.startswith("ILSVRC2012_val_"):
            assert label == TARGETS[name.split("_")[0]]
    assert len(data["stats"]) == 100
    assert data["levels"] == [sorted(c)[74] for c in zip(*data["stats"], strict=True)]
    assert len(data["levels"]) == 12
    assert [r["threads"] for r in data["prices"]] == [1, 2]
    timers = data["times_ns"]
    assert set(timers) == {"convert", "menus", "fixed", "feedback", "greedy"}
    assert all(type(t) is int and t > 0 for t in timers.values())
    assert data["calibration_ns"] > 0 and all(p["profile_ns"] > 0 for p in data["prices"])


def verify_words(game, bundle, plan):
    changed = Counter()
    for votes in range(4096):
        old, route = replay(bundle["fixed"], votes)
        assert old == [m*((votes >> i) & 1) for i, m in enumerate(plan)]
        price = evaluate(*game, old, route)
        assert price == offline(*game, old)[0]
        new, route = replay(bundle["feedback"], votes)
        assert not new[-1] and all(x & y == x for x, y in zip(old, new, strict=True))
        assert all(not m or votes >> i & 1 for i, m in enumerate(new))
        value = evaluate(*game, new, route)
        assert value == offline(*game, new)[0] <= price
        if new != old:
            k = shared(old, new)
            assert value <= cheapest_reference(game, old[:k], plan)
            changed[k] += 1
    print("first changes", sorted(changed.items()))


def audit(game, program, threads, data):
    modes = {**program, "fp32": None, "int8": None}
    table = {k: [] for k in modes}
    with gzip.open(FRESH/f"fresh-{threads}.jsonl.gz") as stream:
        for line, (_, y, name) in zip(stream, data["test"], strict=True):
            actual, label, rows = json.loads(line)
            assert name == actual and y == label and set(rows) == set(modes)
            for key, (votes, top, value, best, ns) in rows.items():
                assert 0 <= top < 1000 and ns > 0
                if modes[key] is None:
                    assert votes == -1
                    masks = [0 if key == "fp32" else 7]*12
                    assert value == best
                else:
                    assert 0 <= votes < 2048
                    masks, route = replay(program[key], votes)
                    assert not masks[-1]
                    assert all(not m or votes >> i & 1 for i, m in enumerate(masks))
                    assert evaluate(*game, masks, route) == value
                    if key.startswith("greedy"):
                        assert masks == [int(key[-1])*((votes >> i) & 1) for i in range(12)]
                    else:
                        assert value == best
                assert value >= best == offline(*game, masks)[0]
                table[key].append((ns, top, top == y, value, value > best, masks))
            assert rows["feedback"][2] <= rows["fixed"][2]
            old, new = (table[k][-1] for k in ("fixed", "feedback"))
            assert old[5] != new[5] or old[1] == new[1]
    return table


def summarize(threads, table, data, programs):
    times = data["times_ns"]
    setup = data["calibration_ns"]+sum(p["profile_ns"] for p in data["prices"])
    setup += sum(t for k, t in times.items() if k != "greedy")
    for mode, rows in table.items():
        print("live", threads, mode, "correct", sum(x[2] for x in rows),
              "suboptimal", sum(x[4] for x in rows), "median ms",
              round(median(x[0] for x in rows)/1e6, 4), "total s",
              round(sum(x[0] for x in rows)/1e9, 5))
    for mode in ("fixed", "fp32", "greedy7", "greedy6"):
        pairs = list(zip(table[mode], table["feedback"], strict=True))
        diff = sum(a[0]-b[0] for a, b in pairs)
        print("reference", threads, mode, "ref only", sum(a[2] and not b[2] for a, b in pairs),
              "feedback only", sum(b[2] and not a[2] for a, b in pairs),
              "different predictions", sum(a[1] != b[1] for a, b in pairs),
              "different masks", sum(a[5] != b[5] for a, b in pairs),
              "median ratio", round(median(a[0]/b[0] for a, b in pairs), 4))
        if mode in ("fixed", "fp32"):
            charge = setup if mode == "fp32" else times["feedback"]
            same_code = programs["feedback"] == programs.get(mode)
            if same_code:
                assert all(a[1:] == b[1:] for a, b in pairs)
            print("net vs", mode, "saved s", round(diff/1e9, 5), "cost s",
                  round(charge/1e9, 5), "after charge s", round((diff-charge)/1e9, 5),
                  "same-mix count", -(-charge*len(pairs)//diff) if diff > 0 and not same_code else None)


def check():
    data = json.loads((FRESH/"fresh.json").read_bytes())
    validate(data)
    games, bundles, info, _ = prepare(data["prices"])
    assert json.loads(json.dumps(info)) == data["compile"]
    print("initial fixed", info["optimum"]["plan"], "with veto", info["plan"])
    print("costs ns", data["calibration_ns"], [p["profile_ns"] for p in data["prices"]],
          data["times_ns"])
    for t, (g, b) in enumerate(zip(games, bundles, strict=True), 1):
        assert {k: table.hex() for k, table in b.items()} == data["programs"][t-1]
        verify_words(g, b, info["plan"])
        for m in (7, 6):
            print("greedy excess", t, m, *check_greedy(g, [m]*11+[0]))
        print("identical program bytes", t, b["fixed"] == b["feedback"],
              b["feedback"] == b["greedy7"])
        summarize(t, audit(g, b, t, data), data, b)


if __name__ == "__main__":
    check()
