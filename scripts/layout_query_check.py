"""Audit live tests and one-query decisions without the model or image files."""
from collections import Counter
import gzip
import json
from statistics import median

from layout_advice_test import ROOT
from layout_lookahead import evaluate, offline
from layout_onboard import immediate
from layout_protect import study
from layout_tail import compile_tail
from layout_tail_check import cohort
from layout_veto import replay
from layout_veto_check import summary


FOLDER = ROOT/"labeled"/"policies"/"protected"


def requests(blob, votes):
    state = positions = 0
    for i in range(12):
        at = 6*state
        if blob[at:at+3] != blob[at+3:at+6]:
            positions |= 1 << i
        state = blob[at+3*(votes >> i & 1)+2]
    assert state == 255
    return positions


def audit():
    images = json.loads((FOLDER/"heldout.json").read_bytes())
    assert len(images) == 5000 and len({name for _, _, name in images}) == 5000
    data = json.loads((FOLDER/"controls.json").read_bytes())
    assert data["threads"] == 2
    charges = data["probes_ns"]
    assert 0 < len(charges) <= 100 and min(charges) > 0
    print("isolated ns", len(charges), min(charges), median(charges), max(charges))
    game, plan, bundle = study(2)
    result, tables = compile_tail(list(cohort().values()), plan, 7, 1, [12])
    assert result["changed"] == 1024
    programs = dict(fixed=bundle["fixed"], probe=tables[-1], once=tables[-1],
                    continued=bundle["feedback_protected"],
                    greedy7=immediate(game, 7), greedy6=immediate(game, 6))
    assert {k: blob.hex() for k, blob in programs.items()} == data["programs"]
    observed = {k: [] for k in (*programs, "fp32")}
    with gzip.open(FOLDER/"queries.jsonl.gz") as stream:
        for line, (_, y, expected) in zip(stream, images, strict=True):
            name, label, rows = json.loads(line)
            assert name == expected and label == y and set(rows) == set(observed)
            for k, (votes, tests, prediction, price, optimum, ns) in rows.items():
                assert 0 <= votes <= tests < 2048 and not (votes & ~tests)
                assert 0 <= prediction < 1000 and ns > 0
                if k == "fp32":
                    assert votes == tests == 0
                    masks = [0]*12
                    assert price == optimum
                else:
                    masks, route = replay(programs[k], votes)
                    assert tests == requests(programs[k], votes)
                    assert price == evaluate(*game, masks, route)
                    if not k.startswith("greedy"):
                        assert price == optimum
                assert price >= optimum == offline(*game, masks)[0]
                observed[k].append((prediction == y, tuple(masks), price, ns, prediction,
                                    tests, price-optimum))
            fixed, probe, once, continued = (observed[k][-1] for k in
                                             ("fixed", "probe", "once", "continued"))
            assert fixed[5] == 33 and rows["probe"][0] == rows["fixed"][0]
            assert probe[5] == once[5] == 33+64*bool(fixed[1][5])
            assert fixed[:3] == probe[:3] and fixed[4] == probe[4]
            assert fixed[1][:6] == once[1][:6] == continued[1][:6]
            assert once[1][6] == continued[1][6] and not any(once[1][7:])
            assert max(once[2], continued[2]) <= fixed[2]
            assert fixed[1] == once[1] or once[1][6] == 7
            assert once[5] == continued[5] or once[1][6] == 7
            assert continued[5] & once[5] == once[5]
            if not once[1][6]:
                assert fixed[1] == once[1] == continued[1]
    return observed


def check():
    table = audit()
    fixed, probe, once, continued = (table[k] for k in ("fixed", "probe", "once", "continued"))
    for name, rows in table.items():
        print("query", name, "correct", sum(x[0] for x in rows),
              "median ms", round(median(x[3] for x in rows)/1e6, 5),
              "suboptimal", sum(x[6] > 0 for x in rows),
              "calls", sorted(Counter(x[5].bit_count() for x in rows).items()),
              "vs fixed", round(median(a[3]/x[3] for a, x in zip(fixed, rows, strict=True)), 5))
    for mode in ("probe", "once", "continued"):
        summary("table "+mode, fixed, table[mode])
    summary("continue after one", once, continued)
    for tested in (False, True):
        ratios = [a[3]/b[3] for a, b in zip(fixed, probe, strict=True)
                  if bool(b[5] & 64) == tested]
        print("query control", tested, len(ratios), round(median(ratios), 6))
    for accepted in (False, True):
        rows = [(a, b) for a, b in zip(once, continued, strict=True)
                if bool(a[1][6]) == accepted]
        print("additional observations", accepted, sum((b[5]^a[5]).bit_count() for a, b in rows),
              "additional changes", sum(a[1] != b[1] for a, b in rows),
              "top1 changed", sum(a[4] != b[4] for a, b in rows))
        print("block 7 accepted", accepted, len(rows), "once to continued",
              round(median(a[3]/b[3] for a, b in rows), 5))


if __name__ == "__main__":
    check()
