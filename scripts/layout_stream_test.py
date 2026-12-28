"""Check the two-stack dispatcher at every commitment and against offline planning."""

import json
from pathlib import Path
import random
import sys

from layout_earliest import decide
from layout_lookahead import offline, transitions
from layout_stream import Dispatcher


def verify(controller, word):
    controller.reset()
    actions = [action for mask in word for action in controller.feed(mask)]
    args = controller.layers, controller.terminal, controller.start
    best, _ = offline(*args, word)
    assert controller.finish() == best and len(actions) == len(word)
    read, state = 0, controller.start
    for i, action in enumerate(actions):
        read = max(read, i+1)
        while True:
            result = decide(controller.layers, controller.bounds, i, state, word[i:read])
            if result is not None:
                break
            read += 1
            assert read <= len(word)
        assert action.block == i+1 and action.read == read
        assert (action.cost_ns, action.layout, action.kernel) == result
        state = action.layout
    return max(a.read-a.block for a in actions), max(sum(a.read == j for a in actions)
                                                     for j in range(1, len(word)+1))


def main(folder):
    rng = random.Random(7051)
    report = {}
    for path in sorted(folder.glob("*.json")):
        capture = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        ctl = Dispatcher(*transitions(name, capture["rows"], capture["final_ns"])[:3])
        report[path.stem] = {key: verify(ctl, word) for key, word in capture["words"].items()}
        for _ in range(512):
            verify(ctl, [rng.randrange(len(t[0])) for t in ctl.layers])
    # Deliberately force long bursts by making it costly to switch layouts.
    for n in (2, 17, 100):
        flexible = [[((0, 0, 0), (0, 1, 1))] for _ in range(2)]
        preserve = [[((0, p, p),)] for p in range(2)]
        final = [[((p, 0, 0),), ((1-p, 0, 0),)] for p in range(2)]
        ctl = Dispatcher([flexible]+[preserve]*(n-2)+[final], (0, 0), 0)
        for last in (0, 1):
            assert verify(ctl, [0]*(n-1)+[last]) == (n-1, n)
    # Exercise ties, blocked transitions and changes in composition direction.
    for _ in range(300):
        def row():
            return tuple((rng.randrange(6), f, f)
                         for f in rng.choice([(0,), (1,), (0, 1), (0, 1)]))
        chain = [[[row(), row()] for _ in range(2)] for _ in range(25)]
        ctl = Dispatcher(chain, (rng.randrange(4), rng.randrange(4)), rng.randrange(2))
        verify(ctl, [rng.randrange(2) for _ in chain])
    assert len(report) == 8
    for key, cases in report.items():
        print(key, cases)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
