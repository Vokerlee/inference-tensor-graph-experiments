"""Cross-check the simultaneous lower bounds, executable codes and timings."""

import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import optima
from layout_hint_cut import prices, verify
from layout_joint_stream import JointStream, widths
from layout_source_records import horizon, timings


def first_read(base, extra):
    for early in range(extra, 34):
        stream = JointStream(base, widths(12, 3, early, extra))
        if stream.count == 1:
            return stream.packets[0]
    raise AssertionError("no packet calendar")


def delay_witness(game, second):
    cut = 1 if second else 7
    a = [0]*12
    if not second:
        a[5] = 2
    b = a.copy()
    b[cut+2] = 4 if second else 2
    assert a[:cut+2] == b[:cut+2]
    left, right = [optima(game, w)[1][cut-1] for w in (a, b)]
    assert left.isdisjoint(right)


def check(directory):
    def load(stem):
        return json.loads((directory/(stem+".json")).read_bytes())

    compiled, records, triangles = map(load, ("clusters", "source", "triangles"))
    for name, first, raw, systematic in (("axis-2-0", 6, 12, 9), ("axis-2-1", 7, 11, 8)):
        game = prices(name)
        delay_witness(game, name.endswith("1"))
        base = Advice(game)
        assert first_read(base, 0) == raw and first_read(base, 1) == first
        desc = compiled[name]["37"]
        assert desc["widths"] == widths(12, 3, first-3, 1)
        assert horizon(desc["widths"], desc["histograms"]) == 3
        assert verify(name, triangles[name]) == systematic > first
        accepted = records[name]["37"]
        assert accepted["routes"] == accepted["equal"] == 64
        assert desc["bytes"] == accepted["receiver_bytes"]
        print(name, accepted["sender_bytes"], desc["bytes"],
              "receiver initial bits", first, "sender preview", 3)
        print(name, json.dumps(timings(directory/(name+".csv"))))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
