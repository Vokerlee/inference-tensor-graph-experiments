"""Replay two inward reductions that deliver a common 32-bit column word.

The verifier moves activation, coefficient and partial tokens one cell per
tick. Token identities are checker metadata, never charged as payload.
"""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from staged_banks import BLOCKS, PANELS
from verify_staged_service import COUNT, FIRST_SOURCE, ISSUE, RESULT

HEIGHT = 128
COLUMNS = 128
STAGES = 2
LATENCY = HEIGHT + COLUMNS - 1 + STAGES
PANELS_TO_CHECK = 4
ISSUES = PANELS_TO_CHECK * BLOCKS
BASE = Path("reports/statistics/2026-12-30-staged-service/staged-service.json")
BASE_SHA = "cf084ad31023fb808e5a196d6d08c33edb4f43cce3e3344a2f413b0845ba746a"


def fold(value):
    """Two endpoint steps, signed quotient and nonnegative remainder."""
    total = (value >> 16) + (value & 65535)
    if total < 0:
        return total + 65535
    if total >= 65535:
        return total - 65535
    return total


def combine(pair, mode):
    x, y = pair
    if mode == "spatial":
        return fold(x) | (fold(y) << 16)
    a, b = mode
    return a * x + b * y


def inputs(arm, row, issue):
    return (row * 47 + issue * 53 + arm * 17) % 255 - 127


def coefficient(arm, row, panel, column):
    return (row * 67 + panel * 43 + column * 73 + arm * 19) % 255 - 127


@dataclass
class Lane:
    """One physical row with separate eastward input and weight links."""

    x: deque
    w: deque
    contexts: list
    outgoing: list

    @classmethod
    def empty(cls):
        return cls(deque([None] * COLUMNS), deque([None] * COLUMNS),
                   [[None] * COLUMNS for _ in range(2)], [None] * COLUMNS)

    def advance(self, clock, arm, row, incoming, *, weight_skew=True):
        issue = clock - row
        x = (issue, inputs(arm, row, issue)) if 0 <= issue < ISSUES else None
        self.x.appendleft(x)
        self.x.pop()
        launch = clock - (row if weight_skew else 0)
        panel, destination = divmod(launch + COLUMNS, BLOCKS)
        weight = None
        if 0 <= panel < PANELS_TO_CHECK and destination < COLUMNS:
            weight = (panel, destination, coefficient(arm, row, panel, destination))
        self.w.appendleft(weight)
        self.w.pop()

        for col, (operand, update, prior) in enumerate(zip(self.x, self.w, incoming)):
            if update and update[1] == col:
                owner, _, value = update
                self.contexts[owner % 2][col] = (owner, value, clock)
            if operand is None:
                assert prior is None
                self.outgoing[col] = None
                continue
            identity, activation = operand
            expected = identity // BLOCKS
            stored = self.contexts[expected % 2][col]
            if not stored or stored[0] != expected or stored[2] >= clock:
                raise ContextConflict(clock, arm, row, col, expected, stored)
            if row:
                previous, total = prior
                assert previous == identity
            else:
                total = 0
            self.outgoing[col] = (identity, total + activation * stored[1])


class ContextConflict(Exception):
    """A missing, premature or overwritten coefficient."""


def replay_arm(arm, *, weight_skew=True):
    rows = [Lane.empty() for _ in range(HEIGHT)]
    empty = [None] * COLUMNS
    results = [[None] * COLUMNS for _ in range(ISSUES)]
    for clock in range(-COLUMNS, ISSUES + HEIGHT + COLUMNS - 2):
        # Descending order consumes the preceding tick's vertical partials.
        for r in reversed(range(HEIGHT)):
            rows[r].advance(clock, arm, r, rows[r - 1].outgoing if r else empty,
                            weight_skew=weight_skew)
        for column, item in enumerate(rows[-1].outgoing):
            if item is not None:
                issue, value = item
                aligned = clock + 1 + STAGES + COLUMNS - 1 - column
                assert aligned == issue + LATENCY
                assert results[issue][column] is None
                results[issue][column] = value
    return results


def check_words():
    arms = [replay_arm(i) for i in range(2)]
    modes = ["spatial", (1, 1), (2, 1), (1, 2), (2, 2)]
    for issue in range(ISSUES):
        panel = issue // BLOCKS
        vectors = [[inputs(a, r, issue) for r in range(HEIGHT)] for a in range(2)]
        for col in range(COLUMNS):
            pair = [arm[issue][col] for arm in arms]
            expected = [sum(x * coefficient(a, r, panel, col)
                            for r, x in enumerate(vec)) for a, vec in enumerate(vectors)]
            assert pair == expected
            x, y = expected
            assert combine(pair, modes[0]) == (x % 65535) + ((y % 65535) << 16)
            for gains in modes[1:]:
                assert combine(pair, gains) == sum(v * g for v, g in zip(expected, gains))
    peak = HEIGHT * 127 ** 2
    assert all(fold(x) == x % 65535 for x in range(-peak, peak + 1))
    return dict(issued_vectors=ISSUES, columns=COLUMNS, modes=len(modes),
                signed_folds=2 * peak + 1, products=ISSUES * COLUMNS * HEIGHT * 2)


def check_contexts():
    """Only boundary events of a panel can limit a periodically reused cell."""
    assert BLOCKS == COLUMNS
    margins = []
    collision_count = 0
    for col in range(COLUMNS):
        # Relative to the local first product of panel j, two alternating slots.
        write = -COLUMNS + col
        old_end = -BLOCKS - 1
        margins.append((write - old_end, -write))
        # One context would overwrite the preceding panel before it is done.
        collision_count += int(write <= -1)
    assert min(min(m) for m in margins) == 1
    assert collision_count == COLUMNS
    try:
        replay_arm(0, weight_skew=False)
    except ContextConflict as error:
        clock, arm, row, col, expected, stored = error.args
        counterexample = dict(clock=clock, arm=arm, row=row, column=col,
                              expected=expected, observed=stored[0])
    else:
        raise AssertionError("Removing the weight skew should break reuse")
    return dict(min_after_use=min(x for x, _ in margins),
                min_before_use=min(y for _, y in margins),
                one_context_conflicting_columns=collision_count,
                unskewed_weights=counterexample)


def connect():
    baseline = BASE.read_bytes()
    assert sha256(baseline).hexdigest() == BASE_SHA
    assert baseline == Path("staged-service.json").read_bytes()
    old = json.loads(baseline)
    assert old["blocks"] == COUNT and old["first_issue"] == FIRST_SOURCE + ISSUE
    assert old["first_result"] == FIRST_SOURCE + RESULT
    assert LATENCY == RESULT - ISSUE
    assert old["results"]["records"] == COUNT * PANELS
    return dict(parent_sha256=BASE_SHA, panels=old["groups"] * PANELS,
                records=COUNT * PANELS, latency=LATENCY, finish_tick=old["finish"],
                staged_lower=old["staged_bound"], fused_lower=old["fused_bound"])


def resources():
    """Byte registers for the stated uncompressed links, alignment and reduction."""
    def lines(height):
        return height * (height - 1) // 2

    skew = 2 * lines(HEIGHT)
    return dict(input_skew=skew, weight_skew=skew,
                serial_skew_per_stream=lines(2 * HEIGHT),
                horizontal_per_stream=2 * HEIGHT * (COLUMNS - 1),
                internal_partial_links=2 * (HEIGHT - 1) * COLUMNS * 4,
                column_alignment=lines(COLUMNS) * 4,
                serial_path_ticks_before_endpoint=2 * HEIGHT + COLUMNS - 1,
                paired_path_ticks_before_endpoint=HEIGHT + COLUMNS - 1)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    record = dict(schedule=connect(), paths=resources(),
                  controls=check_contexts(), replay=check_words())
    output = json.dumps(record, indent=2) + "\n"
    Path("inward-reductions.json").write_text(output)
    print(output)


if __name__ == "__main__":
    main()
