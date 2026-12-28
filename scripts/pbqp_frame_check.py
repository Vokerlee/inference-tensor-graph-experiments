"""Audit one periodic fallback for all 4,224 inputs without a MIP solver."""

from fractions import Fraction
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


def lower_bound(cert, rows, workers):
    if cert is None:
        return
    ratio = cert["ratio"]
    t, scale = cert["cut"], cert["scale"]
    assert t > 0 and scale > 0 and ratio > 0
    reserved = t // ratio
    groups = [[] for _ in range(33)]
    for name, weight in cert["weights"].items():
        assert type(weight) is int and weight > 0
        counts, volume = rows[name]
        deadline = 2*min(counts)
        for j, work in enumerate(counts + [volume]):
            if work <= deadline:
                # The last order has no compulsory service on arbitrary inputs.
                free = reserved if j < 32 else 0
                demand = max(0, work-max(0, deadline-t)-free)
                groups[j].append((demand, weight))
    for group in groups:
        weight = 0
        for need, value in sorted(group):
            weight += value
            assert weight <= need*scale
    charge = Fraction(sum(cert["weights"].values()), scale)
    assert 32*reserved + charge > workers*t
    print("excluded", ratio, "at", t, "mandatory", 32*reserved,
          "extra", charge, "capacity", workers*t)


def frames(batch_size, amounts):
    """Assign consecutive units cyclically across all frames of this interval."""
    rows = [[0]*32 for _ in range(batch_size)]
    index = 0
    for raw, count in sorted(amounts.items(), key=lambda item: int(item[0])):
        j = int(raw)
        assert 0 <= j < 32 and type(count) is int and count > 0
        for _ in range(count):
            rows[index % batch_size][j] += 1
            index += 1
    return rows


def replay(record, graphs):
    workers = record["workers"]
    length = record["frame"]
    assert workers == 8 and 32 <= length*(workers-1)
    # The volume worker runs continuously. Check deadlines even if using
    # only work delivered by the end of the last complete frame.
    pending = {}
    for graph, (counts, volume) in graphs.items():
        d = 2*min(counts)
        if volume > d:
            pending.setdefault(d//length, []).append((graph, counts))
    assert 0 not in pending
    print("backup deadlines", sum(map(len, pending.values())))
    done = [0]*32
    start = 0
    for end, amounts in record["batches"]:
        assert type(end) is int and end > start
        for index, counts in enumerate(frames(end-start, amounts), start+1):
            # For each frame actually lay out the worker rows and test
            # that an order is never expanded twice in a round.
            assert sum(counts) <= (workers-1)*length
            work = [j for j, count in enumerate(counts) for _ in range(count)]
            for t in range(length):
                step = work[t::length]
                assert len(step) == len(set(step)) <= workers-1
                for j in step:
                    done[j] += 1
            assert min(done) >= index
            for graph, prices in pending.pop(index, []):
                assert any(have >= need for have, need in zip(done, prices)), graph
        start = end
    assert not pending and min(done) >= start
    # Repeat frames with one unit per fixed order after this prefix.
    print("verified", len(graphs), "graphs and", start, "frames of length", length)
    lower_bound(record["lower"], graphs, workers)


if __name__ == "__main__":
    replay(json.loads(Path(sys.argv[1]).read_text()), load())
