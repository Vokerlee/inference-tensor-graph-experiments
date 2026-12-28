"""Audit labeled inference without downloading images, weights or PyTorch."""

from collections import Counter
from functools import cache
import gzip
import json
from statistics import median

from layout_advice_test import ROOT
from layout_guard import compile_guard
from layout_immediate import compile_immediate
from layout_lookahead import evaluate, offline, transitions
from layout_synthesis import synthesize


TARGETS = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
    "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
    "n03445777": 574, "n03888257": 701,
}
METHODS = ("fp32", "int8", "latch", "product", "guard", "greedy")
DATA = ROOT/"labeled"


def route_audit(profile):
    prices = profile["model"]
    game = transitions("axis", prices["rows"], prices["final_ns"])[:3]
    table, count = compile_guard(game)
    assert count == profile["words"] and table.pack().hex() == profile["packed"]
    masks = synthesize([game], [[(0,), (0, 7)]]*12)["plan"]
    assert [list(m) for m in masks] == profile["product"]
    control = compile_immediate(game, masks)
    assert control is not None

    @cache
    def verify(mode, asked, word):
        assert 0 <= asked < 4096 and 0 <= word < 4096 and word & ~asked == 0
        actual = [7 if word & (1 << i) else 0 for i in range(12)]
        best, plan = offline(*game, actual)
        issued = []
        p = state = 0
        for i, m in enumerate(actual):
            want = 7 if asked & (1 << i) else 0
            if mode in ("fp32", "int8"):
                assert want == m == (0 if mode == "fp32" else 7)
                k = plan[i]
            elif mode in ("guard", "latch"):
                assert m == (want if want in table.menu(state) else 0)
                k, state = table.issue(state, m)
                if mode == "latch" and m == 0:
                    assert asked >> (i+1) == 0
            elif mode == "product":
                assert m == want and m in masks[i]
                p, k = control[i][p, m]
            else:
                assert mode == "greedy" and m == want
                _, p, k = min((c+(game[1][f] if i == 11 else 0), f, j)
                              for c, f, j in game[0][i][p][m])
            issued.append(k)
        cost = evaluate(*game, actual, issued)
        assert cost >= best and (mode == "greedy" or cost == best)
        return cost, best, int(issued == plan)

    return verify


def summarize(threads, rows):
    print("threads", threads)
    for mode in METHODS:
        records = [r[mode] for _, r in rows]
        correct = sum(r[mode][2] == label for label, r in rows)
        blocks = sum(r[1].bit_count() for r in records)
        restart = sum(bool(r[1] & (r[1]+1)) for r in records)
        drops = sum((r[0] ^ r[1]).bit_count() for r in records)
        excess = [r[3]-r[4] for r in records]
        print(mode, "correct", correct, "blocks", blocks, "resume", restart,
              "veto", drops, "words", len({r[1] for r in records}),
              "excess", sum(x > 0 for x in excess), max(excess),
              "ms", round(median(r[-1] for r in records)*1e-6, 4))
        if mode == "guard":
            print("guard identical routes/logits", sum(r[5] for r in records),
                  sum(r[6] for r in records))
            continue
        win = loss = diff = 0
        paired = []
        for label, item in rows:
            x, y = item["guard"], item[mode]
            win += x[2] == label and y[2] != label
            loss += x[2] != label and y[2] == label
            diff += x[1] != y[1]
            paired.append(y[-1]/x[-1])
        batches = [median(paired[i:i+157]) for i in range(0, len(rows), 157)]
        assert len(batches) == 25
        print("guard vs", mode, "correct only", win, loss, "word diff", diff,
              "paired", round(median(paired), 4), "batches", sum(b > 1 for b in batches))


def check(folder, threads, metadata, source):
    print(folder.name)
    profile = json.loads((folder/f"profile-{threads}.json").read_bytes())
    thresholds = [sorted(col)[74] for col in zip(*source["statistics"], strict=True)]
    assert profile["threads"] == threads and profile["levels"] == thresholds
    assert len(thresholds) == 12
    verify = route_audit(profile)
    print("profile", profile["words"], "slots", len(profile["packed"])//2,
          "product", [i+1 for i, m in enumerate(profile["product"]) if len(m) == 1])
    rows = []
    with gzip.open(folder/f"validation-{threads}.jsonl.gz") as stream:
        for line, (name, wnid) in zip(stream, metadata["validation"], strict=True):
            actual, recorded, records = json.loads(line)
            assert actual == name and recorded == source["classes"][wnid]
            label = TARGETS[wnid]
            assert set(records) == set(METHODS)
            for mode, value in records.items():
                asked, word, top, cost, best, same, equal, ns = value
                assert 0 <= top < 1000 and ns > 0
                assert verify(mode, asked, word) == (cost, best, same)
                if mode == "guard":
                    assert equal in (0, 1) and equal >= same
                else:
                    assert equal == -1
            rows.append((label, records))
    assert len(rows) == 3925
    summarize(threads, rows)


def main(folder=DATA):
    data = json.loads((folder/"training.json").read_bytes())
    assert data["classes"] == TARGETS and len(data["statistics"]) == 100
    assert Counter(row[1] for row in data["calibration"]) == {y: 10 for y in TARGETS.values()}
    assert len({name for name, _ in data["validation"]}) == 3925
    assert {wnid for _, wnid in data["validation"]} == set(TARGETS)
    for threads in (1, 2):
        check(folder, threads, data, data)
    # Reuse the primary WordNet manifest. Require the exact same
    # filename and class at every position in both earlier traces.
    prior = folder/"pilot"
    if prior.exists():
        pilot = json.loads((prior/"training.json").read_bytes())
        assert pilot["sha256"] == data["sha256"] and pilot["seed"] == data["seed"]
        assert pilot["classes"] == TARGETS
        for old, new in zip(pilot["calibration"], data["calibration"], strict=True):
            assert old == new
        for threads in (1, 2):
            check(prior, threads, data, pilot)


if __name__ == "__main__":
    main()
