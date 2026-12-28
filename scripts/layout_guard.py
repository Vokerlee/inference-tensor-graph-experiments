"""A streaming dispatch table for a chain with two boundary layouts.

Input: (layers, restoration_costs, initial_layout). layers[i][p][m] lists
(integer cost, output layout, kernel identifier) for request m at block i
with input layout p. Mask 0 requests FP32. Each nonempty path can always
switch to 0 for the remainder. No external dependencies.

At runtime start in state 0, inspect menu(state), select a request from
the menu and call issue(state, request). A rejected request must be
handled by the caller. The dispatcher never silently changes precision.
"""

from functools import cache
from math import inf


class Dispatch:
    def __init__(self, rows):
        self.rows = rows

    def menu(self, state):
        return tuple(m for m, entry in enumerate(self.rows[state]) if entry is not None)

    def issue(self, state, request):
        if request < 0 or request >= len(self.rows[state]):
            raise ValueError("request outside the alphabet")
        entry = self.rows[state][request]
        if entry is None:
            raise ValueError("incompatible with guaranteed recovery")
        return entry

    def pack(self):
        """One kernel byte and one next-state byte per slot. State 255 terminates."""
        if len(self.rows) > 255 or len({len(r) for r in self.rows}) != 1:
            raise ValueError("byte representation requires a small uniform table")
        blob = bytearray()
        for row in self.rows:
            for entry in row:
                if entry is None:
                    blob.extend((255, 255))
                else:
                    k, nxt = entry
                    if not 0 <= k < 255:
                        raise ValueError("kernel identifier does not fit")
                    blob.extend((k, 255 if nxt is None else nxt))
        return bytes(blob)


def compile_guard(game):
    """Maximize support subject to immediate, irrevocable, recoverable dispatch.

    At each cut, u contains minimum path costs, normalized to minimum zero.
    The emitted path must be shortest to its current layout p. Among paths
    with that cost we only need one representative. A maximal count need
    not imply a greatest language when several layouts tie.
    """
    layers, end, start = game
    if not layers or len(end) != 2 or start not in (0, 1):
        raise ValueError("expected a nonempty two-layout chain")
    tail = [end]
    for layer in reversed(layers):
        if len(layer) != 2 or not layer[0] or len(layer[0]) != len(layer[1]):
            raise ValueError("mismatched request alphabets")
        for row in layer:
            for actions in row:
                if not actions or any(f not in (0, 1) for _, f, _ in actions):
                    raise ValueError("expected a total transition table")
        value = tuple(min(c+tail[-1][f] for c, f, _ in row[0]) for row in layer)
        tail.append(value)
    tail.reverse()
    nodes = {}

    @cache
    def visit(i, u, p):
        if i == len(layers):
            return 1, None
        layer = layers[i]
        row = []
        size = 0
        for m, actions in enumerate(layer[p]):
            v = [inf, inf]
            for other in (0, 1):
                for cost, f, _ in layer[other][m]:
                    v[f] = min(v[f], u[other]+cost)
            best = min(v[f]+tail[i+1][f] for f in (0, 1))
            nxt = tuple(cost-min(v) for cost in v)
            choices = []
            for cost, f, k in actions:
                if u[p]+cost+tail[i+1][f] == best:
                    count, state = visit(i+1, nxt, f)
                    choices.append((-count, f, k, state))
            if not choices:
                if m == 0:
                    raise AssertionError("recovery invariant violated")
                row.append(None)
            else:
                negative, _, k, dest = min(choices)
                row.append((k, dest))
                size -= negative
        signature = tuple(row)
        return size, nodes.setdefault(signature, len(nodes))

    initial = (0, inf) if start == 0 else (inf, 0)
    count, root = visit(0, initial, start)
    # A losing tie choice may have created unused states. Remove those
    # before assigning breadth-first byte indices to the reachable part.
    reverse = list(nodes)
    reachable = {root: 0}
    queue = [root]
    result = []
    for identifier in queue:
        row = []
        for entry in reverse[identifier]:
            if entry is None:
                row.append(None)
                continue
            k, dest = entry
            if dest is not None and dest not in reachable:
                reachable[dest] = len(queue)
                queue.append(dest)
            row.append((k, None if dest is None else reachable[dest]))
        result.append(tuple(row))
    visit.cache_clear()
    return Dispatch(tuple(result)), count


def example():
    # Request 1 at block two prefers layout 1. Committing to that
    # layout at block one is too expensive if FP32 must remain possible.
    game = [
        [[[(0, 0, 0), (1, 1, 1)], [(1, 1, 2)]],
         [[(0, 0, 0)], [(1, 1, 2)]]],
        [[[(0, 0, 0)], [(4, 0, 2)]],
         [[(3, 0, 0)], [(0, 0, 2)]]],
    ], (0, 0), 0
    table, count = compile_guard(game)
    print("Recoverable plans:", count)
    for first in table.menu(0):
        kernel, state = table.issue(0, first)
        print("First request", first, "kernel", kernel, "next menu", table.menu(state))
    assert count == 3


if __name__ == "__main__":
    example()
