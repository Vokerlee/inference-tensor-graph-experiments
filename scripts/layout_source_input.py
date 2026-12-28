"""Generate the same uniform, independently priced inputs for both endpoints."""

import json
from pathlib import Path
from random import Random
import sys

from layout_advice_test import REPLAY
from layout_compile import compress
from layout_lookahead import compile_policy, dispatch, offline, transitions
from layout_source import compile_pair


def generate(name, desc, target):
    record = json.loads((REPLAY/(name+".json")).read_bytes())
    tables = transitions("axis", record["rows"], record["final_ns"])
    game = tables[:3]
    assert game[2] == 0
    direct = compile_policy(*game, 3)
    roots, children = compress(direct, 3, 8)
    code, sender, receiver = compile_pair(tables, desc)
    assert sender.h == 3 and receiver.step == 2
    (target/(name+".src")).write_bytes(sender.data)
    (target/(name+".dst")).write_bytes(receiver.data)
    rng = Random(1314)
    count = 4096
    with (target/(name+".in")).open("w") as stream:
        print(count, len(children), file=stream)
        print(*roots, file=stream)
        for row in children:
            print(*row, file=stream)
        for _ in range(count):
            w = tuple(rng.randrange(8) for _ in range(12))
            _, route = offline(*game, w)
            assert route == dispatch(direct, 0, w, 3)
            packets = tuple(sender.stream(w))
            assert packets == code.encode(w)
            assert route == [k for _, k, _ in code.decode(packets)]
            print(*w, *packets, *route, file=stream)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True)
    payload = sys.argv[3] if len(sys.argv) > 3 else "38"
    for profile, record in json.loads(Path(sys.argv[1]).read_bytes()).items():
        generate(profile, record[payload], out)
