"""Dispatch the current kernel given exactly the precision flags due now.

Use scripts/layout_release.py PROFILE, for example axis-1-1. With no
additional arguments the program asks for one batch of bits at a time.
With --word it simulates an external controller with a recorded trace.
"""

import argparse
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path

from layout_lookahead import step, transitions


ROOT = Path("reports/statistics")
FLAGS = ROOT / "2026-12-28-layout-dispatch/advance/advance.json"
PROFILES = ROOT / "2026-12-28-layout-lookahead/replay"


@dataclass(frozen=True)
class Kernel:
    implementation: int
    layout: int
    price: int


class Release:
    """A callback sees the block and the due (one-based block, bit) pairs."""

    def __init__(self, game, calendar):
        self.layers, self.terminal, self.initial = game
        self.width = calendar["width"]
        self.mask = (1 << self.width)-1
        self.n = len(self.layers)
        deadlines = {(j, bit): when for j, bit, when in calendar["deadlines"]}
        due = [[] for _ in self.layers]
        for j in range(1, self.n+1):
            for bit in range(self.width):
                due[deadlines.get((j, bit), j)-1].append((j, bit))
        self.due = tuple(tuple(d) for d in due)
        self.known = []
        visible = 0
        for fields in self.due:
            visible |= sum(1 << ((j-1)*self.width+b) for j, b in fields)
            self.known.append(visible)
        self.choose = cache(self._choose)

    def publish(self, i, saved, flags):
        if len(flags) != len(self.due[i]) or any(b not in (0, 1) for b in flags):
            raise ValueError(f"expected {len(self.due[i])} binary flags at block {i+1}")
        return saved | sum(value << ((j-1)*self.width+b)
                           for (j, b), value in zip(self.due[i], flags, strict=True))

    def _choose(self, i, p, bits):
        """Account for every completion of the unknown future bits."""
        low = high = self.terminal[1]-self.terminal[0]
        for j in reversed(range(i+1, self.n)):
            shift = j*self.width
            visible = self.known[i] >> shift & self.mask
            fixed = bits >> shift & self.mask
            values = [step(self.layers[j], m, d) for m in range(1 << self.width)
                      if m & visible == fixed for d in (low, high)]
            low, high = min(values), max(values)
        edges = self.layers[i][p][bits >> (i*self.width) & self.mask]
        for c, f, k in edges:
            if all(c+f*d <= price+out*d for price, out, _ in edges for d in (low, high)):
                return Kernel(k, f, c)
        raise ValueError(f"insufficient precision information at block {i+1}")

    def emit(self, read):
        p, saved = self.initial, 0
        for i, fields in enumerate(self.due):
            saved = self.publish(i, saved, read(i+1, fields))
            action = self.choose(i, p, saved)
            yield action
            saved &= ~(self.mask << (i*self.width))
            p = action.layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(p.stem for p in PROFILES.glob("*.json")))
    parser.add_argument("--word", help="one mask digit per block for replay")
    args = parser.parse_args()
    table = json.loads((PROFILES / (args.profile+".json")).read_text())
    model = args.profile.split("-")[0]
    game = transitions(model, table["rows"], table["final_ns"])
    controller = Release(game[:3], json.loads(FLAGS.read_text())[args.profile])
    if args.word is not None and (len(args.word) != controller.n or
            any(b not in "01234567" or int(b) > controller.mask for b in args.word)):
        parser.error(f"provide {controller.n} digits from 0 to {controller.mask}")

    def read(block, fields):
        print(json.dumps(dict(block=block, request=fields)), flush=True)
        if args.word is not None:
            return [(int(args.word[j-1]) >> bit) & 1 for j, bit in fields]
        return [int(x) for x in input().strip()] if fields else []

    price = 0
    for action in controller.emit(read):
        price += action.price
        print(json.dumps(dict(kernel=action.implementation, option=game[4][action.implementation],
                              layout=action.layout, price_ns=action.price)), flush=True)
    print(json.dumps(dict(total_ns=price+controller.terminal[action.layout])))


if __name__ == "__main__":
    main()
