"""Check pinned groups by assigning winners and shuffling compulsory prefixes."""

from functools import cache
from itertools import chain
import json
from pathlib import Path
import sys

from pbqp_service_events_check import pinned_groups, tasks
from pbqp_tape_check import load


def fits(visits, price):
    """Minimum finish over interleavings of prefix increments."""
    @cache
    def earliest(lengths, last):
        if not any(lengths):
            return 0
        if not lengths[last]:
            return float("inf")
        duration, due, _ = visits[last][lengths[last]-1]
        prev = list(lengths)
        prev[last] -= 1
        finish = duration+min(earliest(tuple(prev), j)+price*(j != last)
                              for j in range(len(visits)))
        return finish if finish <= due else float("inf")

    lengths = tuple(map(len, visits))
    value = min(earliest(lengths, j) for j in range(len(visits)))
    earliest.cache_clear()
    return value != float("inf")


def possible(groups, data, price, budget=25000):
    owner = {j: i for i, ids in enumerate(groups) for j in ids}
    work = {j: [] for j in owner}
    decisions = []
    remaining = budget
    for g, (row, volume) in data.items():
        d = 2*min(row)
        if volume > d:
            opts = tuple((w, j) for j, w in enumerate(row) if j in owner and w <= d)
            decisions.append((d, len(opts), g, tuple(sorted(opts))))
    decisions.sort()

    def extend(i):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise TimeoutError("no exhaustive decision within branch budget")
        while i < len(decisions):
            d, _, g, opts = decisions[i]
            if any(work[j] and work[j][-1][1] >= w for w, j in opts):
                i += 1
                continue
            for w, j in opts:
                work[j].append((d, w, g))
                ids = groups[owner[j]]
                if sum(work[k][-1][1] for k in ids if work[k]) <= d:
                    visits = [tasks(work[k]) for k in sorted(ids)]
                    if fits(visits, price) and extend(i+1):
                        return True
                work[j].pop()
            return False
        return True

    return extend(0), budget-remaining


def reduce(groups, data):
    ids = set(chain.from_iterable(groups))
    rows = {g: (work, vol) for g, (work, vol) in data.items() if vol > 2*min(work)}
    assert all(any(w[j] <= 2*min(w) for j in ids) for w, v in rows.values())
    for d in sorted({2*min(w) for w, v in rows.values()}):
        trial = {g: item for g, item in rows.items() if 2*min(item[0]) <= d}
        try:
            ok, states = possible(groups, trial, 1, 1200)
        except TimeoutError:
            continue
        if not ok:
            print("first observed conflict", d, states, len(trial), flush=True)
            rows = trial
            break
    else:
        return None
    for step in (16, 4, 1):
        keys = list(rows)
        for i in reversed(range(0, len(keys), step)):
            skip = set(keys[i:i+step])
            trial = {g: item for g, item in rows.items() if g not in skip}
            try:
                if not possible(groups, trial, 1, 1800)[0]:
                    rows = trial
            except TimeoutError:
                continue
    return list(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    groups = pinned_groups(json.loads((root / "cutoffs/pinned.json").read_bytes())["combined"]["lanes"])
    data = load()
    if len(sys.argv) == 2:
        core = reduce(groups, data)
        Path("pinned-price.json").write_text(json.dumps(core, indent=2)+"\n")
    else:
        core = json.loads(Path(sys.argv[2]).read_bytes())
        assert core
    if core:
        trial = {g: data[g] for g in core}
        free, paid = [possible(groups, trial, fee) for fee in (0, 1)]
        assert free[0] and not paid[0]
        print(groups, core, free, paid)
    else:
        print("No conflict certified.")
