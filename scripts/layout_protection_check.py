"""Audit a protected position on every stream and on separate labeled inputs."""
from collections import Counter
import json
from statistics import median

from layout_advice_test import ROOT
from layout_guard_check import TARGETS
from layout_lookahead import evaluate
from layout_protect import protect, study
from layout_reactive import cheapest_reference, shared
from layout_veto import replay
from layout_veto_check import DATA, audit, summary


def streams(game, plan, program):
    try:
        protect(program["fixed"], plan, [1])
    except ValueError:
        pass
    else:
        raise AssertionError("an incumbent commitment was removed")
    for mode in ("matched", "feedback"):
        before = program[mode]
        after = program[mode+"_protected"]
        first, edits = Counter(), 0
        for votes in range(4096):
            baseline, ref_route = replay(program["fixed"], votes)
            assert baseline == [m*((votes >> i) & 1) for i, m in enumerate(plan)]
            masks, route = replay(after, votes)
            assert (masks, route) == replay(before, votes & 2047)
            assert masks[-1] == 0
            ref_price = evaluate(*game, baseline, ref_route)
            value = evaluate(*game, masks, route)
            assert value <= ref_price
            if masks != baseline:
                k = shared(baseline, masks)
                first[k] += 1
                if mode == "feedback":
                    assert value <= cheapest_reference(game, baseline[:k], plan)
            original, path = replay(before, votes)
            assert masks[:-1] == original[:-1] and route[:-1] == path[:-1]
            edits += original != masks
        print("streams", mode, "first", sorted(first.items()), "differences", edits)


def check_images():
    source = json.loads((ROOT/"labeled"/"training.json").read_bytes())
    used = {name for _, _, name in source["calibration"]}
    used.update(name for name, _ in source["validation"])
    for split in ("work", "price"):
        used.update(name for _, _, name in json.loads((DATA/split/"heldout.json").read_bytes()))
    path = DATA/"protected"
    images = json.loads((path/"heldout.json").read_bytes())
    assert len(images) == len({n for _, _, n in images}) == 5000
    assert used.isdisjoint(n for _, _, n in images)
    assert Counter(y for _, y, _ in images) == {y: 500 for y in TARGETS.values()}
    for _, label, name in images:
        if not name.startswith("ILSVRC2012_val_"):
            assert label == TARGETS[name.split("_")[0]]
    return path, images


def comparison(path, images, threads):
    game, plan, programs = study(threads)
    streams(game, plan, programs)
    tables = audit(path, images, threads, game, programs, False)
    fixed = tables["fixed"]
    for mode in ("matched", "feedback"):
        left = tables[mode]
        right = tables[mode+"_protected"]
        summary("live "+mode, fixed, left)
        summary("live "+mode+" protected", fixed, right)
        summary("switch "+mode, left, right)
        summary("narrow "+mode, tables["narrow"], right)
        summary("reference "+mode, tables["fp32"], right)
        for old, a, b in zip(fixed, left, right, strict=True):
            assert b[1][-1] == 0 and a[1][:-1] == b[1][:-1]
            if mode == "feedback":
                assert a[2] <= old[2] and b[2] <= old[2]
                if old[1] != b[1]:
                    k = shared(old[1], b[1])
                    assert k == 7
                    assert b[2] <= cheapest_reference(game, old[1][:k], plan) <= old[2]
        print(mode, "against fp32", round(median(x[3]/y[3] for x, y in
              zip(tables["fp32"], right, strict=True)), 4))
    return tables


def check():
    path, images = check_images()
    a = comparison(path, images, 2)
    b = comparison(path, images, 1)
    for k in a:
        pairs = list(zip(a[k], b[k], strict=True))
        print("across captures", k,
              "mask differences", sum(x[1] != y[1] for x, y in pairs),
              "prediction differences", sum(x[4] != y[4] for x, y in pairs))


if __name__ == "__main__":
    check()
