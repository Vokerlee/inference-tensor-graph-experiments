"""Audit live and matched precision decisions using the standard library only."""
from collections import Counter
import gzip
import json
from statistics import median

from layout_advice_test import ROOT
from layout_deploy import programs as checked
from layout_feedback_table import compile_study
from layout_guard_check import TARGETS
from layout_lookahead import evaluate, offline
from layout_reactive import cheapest_reference, shared
from layout_upgrade import units
from layout_veto import programs as workload, replay


DATA = ROOT/"labeled"/"policies"


def summary(name, before, after):
    """Report observed differences only. Images are not a population sample."""
    a, b = before, after
    paired = [x[3]/y[3] for x, y in zip(a, b, strict=True)]
    assert len(paired) in (1000, 3925, 5000)
    size = len(paired)//25
    batches = [median(paired[i:i+size]) for i in range(0, len(paired), size)]
    assert len(batches) == 25
    print(name, "fixed-only", sum(x[0] and not y[0] for x, y in zip(a, b)),
          "new-only", sum(y[0] and not x[0] for x, y in zip(a, b)),
          "changed", sum(x[1] != y[1] for x, y in zip(a, b)),
          "price: worse", sum(x[2] < y[2] for x, y in zip(a, b)),
          "sum ratio", round(sum(x[2] for x in a)/sum(y[2] for y in b), 4),
          "time: median ratio", round(median(paired), 4),
          "batches", sum(r > 1 for r in batches), round(min(batches), 4), round(max(batches), 4))

    # The multiset of live approvals can be different after a change.
    # Check that a difference in prediction requires a changed mask.
    for changed in (False, True):
        group = [(x, y) for x, y in zip(a, b) if (x[1] != y[1]) == changed]
        if not group:
            continue
        if not changed:
            assert all(x[4] == y[4] for x, y in group)
        print(name, "different" if changed else "same", len(group),
              "prediction changes", sum(x[4] != y[4] for x, y in group),
              "time ratio", round(median(x[3]/y[3] for x, y in group), 4))
    if name.startswith("live "):
        gaps = [y[2]-x[2] for x, y in zip(a, b)]
        if max(gaps) > 0:
            i = gaps.index(max(gaps))
            print(name, "largest increase", gaps[i], "ns", "index", i,
                  "masks", a[i][1], b[i][1])


def audit(folder, items, threads, game, bundle, matched):
    print("study", folder.name, threads)
    saved = json.loads((folder/f"programs-{threads}.json").read_bytes())
    assert {k: v.hex() for k, v in bundle.items()} == saved
    static = {"fp32": 0, "int8": 7}
    if folder.name == "protected":
        assert not matched
        changes = set()  # Compared in layout_protection_check.
    elif folder.name == "feedback":
        assert not matched
        changes = {k for k in bundle if k.endswith(("_matched", "_feedback"))}
        assert len(changes) == 4
    else:
        changes = {k for k in bundle if k.endswith("_safe" if matched else "_upgrade")}
        assert len(changes) == (2 if len(items) == 3925 else 3)
    live = {k: [] for k in list(bundle)+list(static)}
    pairs = {k: {"fixed": [], "safe": []} for k in changes}

    def verify(key, votes, row, label):
        top, price, ns = row
        assert 0 <= top < 1000 and price > 0 and ns > 0
        if key in static:
            assert votes == -1
            masks = [static[key]]*12
        else:
            assert 0 <= votes < 4096
            masks, route = replay(bundle[key], votes)
            assert all(not m or votes >> i & 1 for i, m in enumerate(masks))
            assert price == evaluate(*game, masks, route)
        assert price == offline(*game, masks)[0]
        return top == label, tuple(masks), price, ns, top

    with gzip.open(folder/f"heldout-{threads}.jsonl.gz") as stream:
        for line, (_, label, name) in zip(stream, items, strict=True):
            actual, target, records = json.loads(line)
            assert (name, label) == (actual, target)
            if matched:
                extra = records.pop("paired")
                assert set(extra) == changes
                for new, pair in extra.items():
                    old = new.removesuffix("safe")+"fixed"
                    votes = records[new][0]
                    before = verify(old, votes, pair["fixed"], label)
                    after = verify(new, votes, pair["safe"], label)
                    assert all(not m & ~b for m, b in zip(before[1], after[1], strict=True))
                    assert after[2] <= before[2]
                    assert (before[1] == after[1]) == (before[2] == after[2])
                    assert pair["safe"][:2] == records[new][1:3]
                    pairs[new]["fixed"].append(before)
                    pairs[new]["safe"].append(after)
            assert set(records) == set(live)
            for key, (votes, *row) in records.items():
                live[key].append(verify(key, votes, row, label))

    for key, rows in live.items():
        print(key, "bytes", len(bundle.get(key, b"")),
              "correct", sum(r[0] for r in rows),
              "mean units", round(sum(sum(map(units, r[1])) for r in rows)/len(rows), 2),
              "ms", round(median(r[3] for r in rows)/1e6, 4))
    for k in sorted(changes):
        old = k.rsplit("_", 1)[0]+"_fixed"
        summary("live "+k, live[old], live[k])
        if matched:
            summary("paired "+k, pairs[k]["fixed"], pairs[k]["safe"])
            assert [r[4] for r in pairs[k]["safe"]] == [r[4] for r in live[k]]
    return live


def check():
    source = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    used = {name for _, _, name in source["calibration"]}
    used.update(name for name, _ in source["validation"])
    first = None
    for folder in ("work", "repeat", "price"):
        path = DATA/folder
        rows = json.loads((path/"heldout.json").read_bytes())
        assert len(rows) == 1000 and len({name for _, _, name in rows}) == 1000
        assert Counter(y for _, y, _ in rows) == {y: 100 for y in TARGETS.values()}
        for _, label, name in rows:
            if not name.startswith("ILSVRC2012_val_"):
                assert TARGETS[name.split("_")[0]] == label
        if folder == "repeat":
            assert [(y, n) for _, y, n in rows] == first
        else:
            assert used.isdisjoint(n for _, _, n in rows)
            used.update(n for _, _, n in rows)
            if folder == "work":
                first = [(y, n) for _, y, n in rows]
        matched = folder == "price"
        programs = checked() if matched else workload()
        a, b = [audit(path, rows, *args, matched) for args in programs]
        for key in a:
            print("across", key, "masks", sum(x[1] != y[1] for x, y in zip(a[key], b[key])),
                  "predictions", sum(x[4] != y[4] for x, y in zip(a[key], b[key])))

    path = DATA/"validation"
    rows = json.loads((path/"heldout.json").read_bytes())
    assert len(rows) == len({n for _, _, n in rows}) == 3925
    assert [(n, y) for _, y, n in rows] == [(n, TARGETS[w]) for n, w in source["validation"]]
    threads, game, tables = list(checked())[1]
    requested = ("full_block_fixed", "full_block_safe",
                 "full_mixed_fixed", "full_mixed_safe", "primary_mixed_fixed")
    bundle = {key: tables[key] for key in requested}
    original = audit(path, rows, threads, game, bundle, True)
    path = DATA/"feedback"
    assert json.loads((path/"heldout.json").read_bytes()) == rows
    programs, fixed = {}, {}
    for scope in ("full", "primary"):
        same_game, plan, variants = compile_study(scope=scope)
        assert same_game == game
        fixed[scope] = plan
        programs.update({scope+"_block_"+k: v for k, v in variants.items()})
    assert programs["full_block_fixed"] == bundle["full_block_fixed"]
    assert programs["full_block_matched"] == bundle["full_block_safe"]
    repeated = audit(path, rows, threads, game, programs, False)
    for scope, plan in fixed.items():
        key = scope+"_block_"
        old = repeated[key+"fixed"]
        guarded = repeated[key+"feedback"]
        for before, after in zip(old, guarded, strict=True):
            if before[1] == after[1]:
                assert before[2] == after[2]
                continue
            k = shared(before[1], after[1])
            assert k == (7 if scope == "full" else 12)
            cap = cheapest_reference(game, before[1][:k], plan)
            assert after[2] < cap <= before[2]
    for key in ("fp32", "int8", "full_block_fixed", "full_block_safe"):
        repeat = repeated[key.replace("_safe", "_matched")]
        print("validation versus feedback", key, "changed masks",
              sum(a[1] != b[1] for a, b in zip(original[key], repeat, strict=True)),
              "changed predictions", sum(a[4] != b[4] for a, b in zip(original[key], repeat)))


if __name__ == "__main__":
    check()
