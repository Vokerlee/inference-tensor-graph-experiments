"""Bound backup orders started only after a batch runs out of fresh graphs.

One time unit is a prefix expansion. This calculation prices no setup
or transfer. It is an upper bound on reductions of rounds in this model,
not on seconds saved or on schedules that change earlier work.
"""
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


def audit(rows, workers):
    # All filters are ready at zero. Once assigned, a primary cannot be
    # interrupted except by the completion of a different proof of its graph.
    # The last graph on each worker may have a useful backup.
    last = [None]*workers
    free = [0]*workers
    for i, (_, volume) in enumerate(rows):
        k = min(range(workers), key=lambda x: (free[x], x))
        last[k] = i
        free[k] += volume
    assert min(free) > 0
    start, finish = min(free), max(free)
    best = [min(rows[i][0]) for i in last]
    # At first idleness no more than p-1 jobs survive. A lower bound
    # pretends one spare per job is available immediately, without charge.
    unlimited = max(min(end, start+cost) for end, cost in zip(free, best))
    # A feasible hindsight solution runs a single backup. Choose both
    # order and target in hindsight, so this is not an online guarantee.
    one = min(max(min(end, start+best[j]) if i == j else end
                  for i, end in enumerate(free)) for j in range(workers))
    static = max(sum(n for _, n in rows[i::workers]) for i in range(workers))
    work = sum(n for _, n in rows)
    split = (work+workers-1)//workers
    assert start <= unlimited <= one <= finish and split <= finish
    return dict(static=static, fifo=finish, split=split, one=one, unlimited=unlimited,
                tail=finish-start, work=work)


def run():
    data = load()
    result = {}
    for model in ("taesd3", "taef1"):
        result[model] = {}
        for workers in (2, 4, 8, 16):
            rows = [audit([data[f"{model}/{64*i+c}"] for c in range(64)], workers)
                    for i in range(33)]
            total = {k: sum(row[k] for row in rows) for k in rows[0]}
            result[model][workers] = dict(layers=rows, total=total)
            print(model, workers, "ratios", *(round(total[k]/total["fifo"], 5)
                  for k in ("static", "split", "one", "unlimited")), "layers",
                  sum(row["unlimited"] < row["fifo"] for row in rows),
                  sum(row["one"] == row["unlimited"] for row in rows))
    return result


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)+"\n"
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_text() == result
    else:
        Path("backup.json").write_text(result)
