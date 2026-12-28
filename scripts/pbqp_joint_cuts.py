"""Necessary joint service and live-state tests for minimum PBQP menus.

Each obligation is (serial prefix, deadline). Keep only undominated
obligations on the same attempt, testing capacity both at worker cuts
and on the interval packing relaxation. Passing both is not sufficient.
"""

from functools import cache
from itertools import product
import json
from pathlib import Path

from pbqp_tape_check import load


def menus(rows):
    groups = []
    for channel in (299, 460, 750, 808, 761, 105, 1892):
        work, vol = rows[f"taef1/{channel}"]
        assert vol > 2*min(work)
        group = [j for j, w in enumerate(work) if w <= 2*min(work)]
        assert all(set(group).isdisjoint(x) for x in groups)
        groups.append(group)
    hard = [work for work, vol in rows.values() if vol > 2*min(work)]
    return [tuple(sorted(ids)) for ids in product(*groups)
            if all(min(w[j] for j in ids) <= 2*min(w) for w in hard)]


def obligations(rows, menu):
    return {g: tuple((j, w[j], 2*min(w)) for j in menu if w[j] <= 2*min(w))
            for g, (w, v) in rows.items() if v > 2*min(w)}


def can_pack(state):
    jobs = []
    for _, needs in state:
        length = max(w for w, d in needs)
        jobs.append((length + min(d-w for w, d in needs), length))
    jobs.sort()

    @cache
    def assign(index, loads):
        if index == len(jobs):
            return True
        due, length = jobs[index]
        for k, start in enumerate(loads):
            if start+length > due:
                return False
            if k and loads[k-1] == start:
                continue
            new = loads[:k]+(start+length,)+loads[k+1:]
            if assign(index+1, tuple(sorted(new))):
                return True
        return False

    answer = assign(0, (0,)*5)
    assign.cache_clear()
    return answer


def possible(state, budget, individual=None):
    longest = {}
    sums = {}
    total = 0
    for j, needs in state:
        n = max(w for w, d in needs)
        total += n
        sums[j] = sums.get(j, 0) + n
        longest[j] = max(longest.get(j, 0), n)
    if individual is not None and any(sums[j]-n > individual for j, n in longest.items()):
        return False
    if total - sum(longest.values()) > budget:
        return False
    if not can_pack(state):
        return False
    for t in {d for _, needs in state for w, d in needs}:
        used = sum(max(max(0, w-max(0, d-t)) for w, d in needs) for _, needs in state)
        if used > 4*t:
            return False
    return True


def extend(state, job):
    order, cost, due = job
    for index, (j, needs) in enumerate(state):
        if order == j:
            keep = tuple((w, d) for w, d in needs if w > cost or d < due)
            replacement = (j, tuple(sorted((*keep, (cost, due)))))
            yield tuple(sorted(state[:index]+(replacement,)+state[index+1:]))
    yield tuple(sorted((*state, (order, ((cost, due),)))))


def cover(cases, budget, limit=12000, *, individual=None):
    choices = sorted(cases.values(), key=lambda c: (len(c), min(w for _, w, _ in c) <= budget, min(d-w for _, w, d in c), -c[0][2], c))

    @cache
    def search(state):
        if search.cache_info().misses > limit:
            raise TimeoutError
        if not possible(state, budget, individual):
            return None
        for group in choices:
            if any(w >= n and d <= deadline for j, n, deadline in group
                   for k, needs in state if k == j for w, d in needs):
                continue
            for option in group:
                for new in extend(state, option):
                    witness = search(new)
                    if witness is not None:
                        return witness
            return None
        return state

    try:
        witness = search(())
        return witness, search.cache_info().misses
    finally:
        search.cache_clear()


def shrink(full, cap):
    cases = full.copy()
    step = (len(cases)+1)//2
    while step:
        names = list(cases)
        for i in reversed(range(0, len(names), step)):
            trial = {k: v for k, v in cases.items() if k not in names[i:i+step]}
            try:
                if cover(trial, cap, 700)[0] is None:
                    cases = trial
            except TimeoutError:
                continue
        step //= 2
    return list(cases)


if __name__ == "__main__":
    data = load()
    results = []
    for menu in menus(data):
        cases = obligations(data, menu)
        print(menu, flush=True)
        for j in menu:
            forced = [(g, w, d) for g, group in cases.items() if len(group) == 1
                      for order, w, d in group if order == j]
            if forced:
                print(j, "first", min(forced, key=lambda a: a[2]-a[1]),
                      "longest", max(forced, key=lambda a: a[1]), flush=True)
        for cap in (1740, 266):
            try:
                plan, states = cover(cases, cap)
            except TimeoutError:
                print("limit", cap, flush=True)
                continue
            print("cap", cap, "states", states, "plan", plan, flush=True)
            row = dict(menu=menu, cap=cap, candidate=plan)
            if plan is None:
                row["witness"] = shrink(cases, cap)
                print("witness", row["witness"], flush=True)
            results.append(row)
            if plan is None:
                break
        Path("joint-cuts.json").write_text(json.dumps(results, indent=2)+"\n")
