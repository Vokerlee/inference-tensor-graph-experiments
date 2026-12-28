"""Recheck both sides of each measured message-price threshold."""

import json
from pathlib import Path
import sys

from layout_advice_test import REPLAY
from layout_lookahead import transitions
from layout_message_game import feasible
from layout_message_sets import check


def verify(path):
    check()
    costs = json.loads(path.read_bytes())
    assert set(costs) == {f.stem for f in REPLAY.glob("*-?-?.json")}
    for name, row in costs.items():
        data = json.loads((REPLAY/(name+".json")).read_bytes())
        game = transitions(name.split("-")[0], data["rows"], data["final_ns"])[:3]
        assert row[-1] == 0 and all(a > b for a, b in zip(row, row[1:]))
        for bits, target in enumerate(row):
            assert feasible(game, 1 << bits, target)[0]
            if target:
                assert not feasible(game, 1 << bits, target-1)[0]
        print(name, row, flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
