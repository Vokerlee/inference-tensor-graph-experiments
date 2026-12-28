"""Independently replay all winning timetables and exclude the next fee."""

from fractions import Fraction
from functools import cache
import json
from pathlib import Path
import sys

from pbqp_minimax_check import timetable
from pbqp_tape_check import load


def service(rounds, size, fee):
    full, rest = divmod(max(rounds, 0), size+fee)
    return full*size+max(0, rest-fee)


def exclude(core, data, size, fee):
    cuts = tuple(core["cuts"])
    assert all(type(t) is int and t > 0 for t in cuts)
    constraints = []
    for graph in core["graphs"]:
        work, vol = data[graph]
        d = 2*min(work)
        assert vol > d
        opts = []
        for j, w in enumerate(work):
            if w > service(d, size, fee):
                continue
            # Give this order all frames after the cut. What remains
            # has to fit in the earlier frames, each of capacity size.
            residual = [max(0, w-service(d-t*(size+fee), size, fee)) for t in cuts]
            opts.append((j, tuple((r+size-1)//size for r in residual)))
        constraints.append(opts)
    constraints.sort(key=lambda c: (len(c), -min((sum(v) for j, v in c), default=0)))

    @cache
    def possible(i, used):
        if i == len(constraints):
            return True
        changes = []
        for j, need in constraints[i]:
            updates = []
            for t, old, target in zip(cuts, used, need, strict=True):
                row = old[:j]+(max(old[j], target),)+old[j+1:]
                if sum(row) > 4*t:
                    break
                updates.append(row)
            else:
                if tuple(updates) == used:
                    return possible(i+1, used)
                changes.append(tuple(updates))
        return any(possible(i+1, v) for v in changes)

    assert not possible(0, ((0,)*32,)*len(cuts))
    return possible.cache_info().currsize


def replay(picks, data, size, fee):
    rows = {}
    for graph, (row, vol) in data.items():
        d = 2*min(row)
        if vol <= d:
            continue
        j = picks[graph]
        assert type(j) is int and 0 <= j < 32
        prior, last_index = divmod(row[j]-1, size)
        deadline = 1+(d-fee-last_index-1)//(size+fee)
        assert deadline > prior
        rows[graph] = (deadline, {j: prior+1})
    by_order = timetable(rows, picks, 4)
    slots = {}
    for j, frames in enumerate(by_order):
        for t in frames:
            active = slots.setdefault(t, set())
            assert j not in active and len(active) < 4
            active.add(j)
    worst = Fraction()
    winning = 0
    for work, vol in data.values():
        finish = vol
        for w, frames in zip(work, by_order, strict=True):
            i, step = divmod(w-1, size)
            if i < len(frames):
                finish = min(finish, (frames[i]-1)*(size+fee)+fee+step+1)
        assert finish <= 2*min(work)
        worst = max(worst, Fraction(finish, min(work)))
        winning += finish < vol
    return dict(worst=str(worst), before_volume=winning, orders=sum(map(bool, by_order)))


def audit(results):
    data = load()
    assert len(data) == 4224 and set(results) == {str(2**i) for i in range(14)}
    summary = {}
    for key, entry in results.items():
        fee = entry["fee"]
        assert type(fee) is int and fee >= -1
        size = int(key)
        count = exclude(entry["core"], data, size, fee+1)
        record = dict(fee=fee, states=count)
        if fee >= 0:
            record.update(replay(entry["assignment"], data, size, fee))
        else:
            assert entry["assignment"] is None
        print(key, record, flush=True)
        summary[key] = record
    return summary


if __name__ == "__main__":
    report = audit(json.loads(Path(sys.argv[1]).read_bytes()))
    if len(sys.argv) > 2:
        assert report == json.loads(Path(sys.argv[2]).read_bytes())
    else:
        Path("service.json").write_text(json.dumps(report, indent=2)+"\n")
