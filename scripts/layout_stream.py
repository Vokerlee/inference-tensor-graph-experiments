"""Stream optimal layout decisions. Feed one externally specified mask at a time."""

import argparse
from dataclasses import asdict, dataclass
import json
from math import inf
from pathlib import Path
import sys

from layout_lookahead import extrema, transitions


def product(a, b):
    """Compose two tables in temporal order. Each is a row-major 2x2 matrix."""
    return tuple(min(a[i]+b[j], a[i+1]+b[j+2]) for i in (0, 2) for j in (0, 1))


def matrix(layer, mask):
    result = [inf]*4
    for p, row in enumerate(layer):
        for price, f, _ in row[mask]:
            result[2*p+f] = min(price, result[2*p+f])
    return tuple(result)


def apply(a, delta):
    return min(a[2], a[3]+delta) - min(a[0], a[1]+delta)


class Future:
    """FIFO with an ordered product. Each element changes stacks at most once."""

    def __init__(self):
        self.front = []
        self.back = []

    def push(self, mask, transform):
        agg = product(self.back[-1][2], transform) if self.back else transform
        self.back.append((mask, transform, agg))

    def pop(self):
        if not self.front:
            while self.back:
                mask, transform, _ = self.back.pop()
                agg = product(transform, self.front[-1][1]) if self.front else transform
                self.front.append((mask, agg))
        return self.front.pop()[0] if self.front else None

    def endpoints(self, bounds):
        a, b = bounds
        if self.back:
            transform = self.back[-1][2]
            a, b = apply(transform, a), apply(transform, b)
        if self.front:
            transform = self.front[-1][1]
            a, b = apply(transform, a), apply(transform, b)
        return min(a, b), max(a, b)


@dataclass(frozen=True)
class Decision:
    block: int
    read: int
    kernel: int
    layout: int
    cost_ns: int


class Dispatcher:
    """Build once per profile. After reset, feed() sees only the next mask."""

    def __init__(self, layers, terminal, start, *, nominal=None, budget=None):
        self.layers = layers
        self.terminal = terminal
        self.start = start
        if (nominal is None) != (budget is None):
            raise ValueError("specify both nominal masks and a change budget")
        self.nominal = None if nominal is None else tuple(nominal)
        self.budget = budget
        if nominal is None:
            self.bounds = extrema(layers, terminal)
        else:
            from layout_backlog import budget_bounds

            if len(self.nominal) != len(layers):
                raise ValueError("expected one nominal mask per block")
            capacity = 0
            for m, table in zip(self.nominal, layers, strict=True):
                if type(m) is not int or not 0 <= m < len(table[0]):
                    raise ValueError("invalid nominal request")
                capacity += (len(table[0])-1).bit_length()
            if type(budget) is not int or not 0 <= budget <= capacity:
                raise ValueError(f"expected a change budget from 0 to {capacity}")
            self.bounds = budget_bounds(layers, terminal, self.nominal, budget)
        self.reset()

    def reset(self):
        self.remaining = self.budget
        self.layout = self.start
        self.read = self.block = 0
        self.current = None
        self.future = Future()
        self.cost = 0

    def feed(self, mask):
        if self.read == len(self.layers):
            raise ValueError("all requests have already arrived")
        table = self.layers[self.read]
        if type(mask) is not int or not 0 <= mask < len(table[0]):
            raise ValueError(f"invalid request at block {self.read+1}")
        if self.nominal is not None:
            changes = (mask ^ self.nominal[self.read]).bit_count()
            if changes > self.remaining:
                raise ValueError(f"change budget exceeded at block {self.read+1}")
            self.remaining -= changes
        self.read += 1
        if self.current is None:
            self.current = mask
        else:
            self.future.push(mask, matrix(table, mask))
        bounds = self.bounds[self.read]
        if self.nominal is not None:
            bounds = bounds[self.remaining]
        actions = []
        while self.current is not None:
            extremes = self.future.endpoints(bounds)
            choices = self.layers[self.block][self.layout][self.current]
            for c, f, k in choices:
                if all(c+f*d <= t+g*d for t, g, _ in choices for d in extremes):
                    break
            else:
                break
            self.layout = f
            self.block += 1
            self.cost += c
            actions.append(Decision(self.block, self.read, k, f, c))
            self.current = self.future.pop()
        return actions

    def finish(self):
        if self.block != len(self.layers):
            raise ValueError(f"expected {len(self.layers)} requests, got {self.read}")
        return self.cost + self.terminal[self.layout]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--model", choices=("axis", "mobile"), required=True)
    parser.add_argument("--recorded", choices=("0", "25", "50", "100", "stress"))
    parser.add_argument("--nominal", choices=("0", "25", "50", "100"))
    parser.add_argument("--budget", type=int, help="maximum number of changed precision bits")
    args = parser.parse_args()
    capture = json.loads(args.profile.read_bytes())
    layers, terminal, start, _, options = transitions(
        args.model, capture["rows"], capture["final_ns"])
    nominal = capture["words"].get(args.nominal)
    controller = Dispatcher(layers, terminal, start, nominal=nominal, budget=args.budget)
    masks = (capture["words"][args.recorded] if args.recorded is not None
             else (int(line.strip()) for line in sys.stdin))
    for mask in masks:
        actions = [dict(**asdict(item), option=options[item.kernel])
                   for item in controller.feed(mask)]
        print(json.dumps(dict(received=controller.read, actions=actions)), flush=True)
    print(json.dumps(dict(total_ns=controller.finish())))


if __name__ == "__main__":
    main()
