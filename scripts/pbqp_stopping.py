"""What does the repetition bound imply when each search stops on its first proof?"""

from collections import defaultdict
import json
from pathlib import Path
import sys

from pbqp_tape_check import load


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry")
CUTOFFS = ROOT / "races/cutoffs"


def read(path):
    return json.loads(path.read_bytes())


def runs(lanes, retain):
    jobs = defaultdict(list)
    for lane in lanes:
        for a, b, j, r in lane:
            jobs[j, 0 if j in retain else r].append((a, b))
    return {key: sorted(times) for key, times in jobs.items()}


def peak(jobs):
    return 1+max(sum(times[0][0] <= t < times[-1][1] for times in jobs.values())
                 for t in (segments[0][0] for segments in jobs.values()))


def finish(jobs, counts, volume):
    winner = (volume, -1, -1)
    for (j, r), spans in jobs.items():
        need = counts[j]
        for a, b in spans:
            if a >= winner[0]:
                break
            if need <= b-a:
                winner = min(winner, (a+need, j, r))
                break
            need -= b-a
    return winner


def duplicated(jobs, stop):
    lengths = defaultdict(list)
    for (j, r), spans in jobs.items():
        lengths[j].append(sum(max(0, min(stop, b)-a) for a, b in spans))
    return sum(sum(x)-max(x) for x in lengths.values())


def snapshot(rows, lanes, *, training):
    reset = runs(lanes, set())
    orders = {j for j, _ in reset}
    retain = runs(lanes, orders)
    repeated_orders = {j for j in orders if sum(k == j for k, _ in reset) > 1}
    single = {j: runs(lanes, {j}) for j in sorted(repeated_orders)}
    assert all(peak(s) <= 7 for s in single.values())
    assert peak(reset) == 6 and peak(retain) == 7
    first = {name: finish(reset, *case) for name, case in rows.items()}
    oracle = {name: finish(retain, *case) for name, case in rows.items()}
    delays = {g: stop-oracle[g][0] for g, (stop, _, _) in first.items()}
    assert min(delays.values()) >= 0
    by_order = {}
    best = dict.fromkeys(rows, 0)
    for j, trace in single.items():
        gain = {g: first[g][0]-finish(trace, *case)[0] for g, case in rows.items()}
        assert min(gain.values()) >= 0
        by_order[str(j)] = dict(earlier=sum(t > 0 for t in gain.values()),
                                total=sum(gain.values()), worst=max(gain.values()))
        best = {g: max(best[g], gain[g]) for g in rows}
    assert best == delays
    misses = [sum(t > 2*min(rows[g][0]) for g, (t, _, _) in policy.items())
              for policy in (first, oracle)]
    # Executing duplicate steps and delaying the first proof are distinct events.
    winner = {}
    paid = {}
    for g, (stop, j, r) in first.items():
        paid[g] = duplicated(reset, stop)
        if j != -1:
            winner[j, r] = max(winner.get((j, r), (0, "")), (rows[g][0][j], g))
    charged = 0
    witnesses = []
    for j in sorted({k for k, _ in winner}):
        used = sorted((reset[k, r][0][0], n, g)
                      for (k, r), (n, g) in winner.items() if k == j)
        if len(used) < 2:
            continue
        assert all(x[1] < y[1] for x, y in zip(used, used[1:]))
        repeated = sum(n for _, n, _ in used[:-1])
        g = used[-1][-1]
        assert delays[g] >= repeated
        witnesses.append(dict(order=j, graph=g, prefix=repeated, delay=delays[g]))
        charged += repeated
    if training:
        assert charged == max(paid.values()) == 1741
        assert max(delays.values()) == 1474
        assert sum(delays.values()) >= charged and misses == [0, 0]
    worst = max(delays, key=delays.get)
    return dict(graphs=len(rows), reset_misses=misses[0], saved_misses=misses[1],
                reset_rounds=sum(v[0] for v in first.values()),
                saved_rounds=sum(v[0] for v in oracle.values()),
                repeated=sum(paid.values()), paying=sum(v > 0 for v in paid.values()),
                full=sum(v == 1741 for v in paid.values()), delayed=sum(v > 0 for v in delays.values()),
                total_delay=sum(delays.values()), worst=worst, worst_delay=delays[worst],
                reset_at_worst=first[worst][0], saved_at_worst=oracle[worst][0],
                witnesses=witnesses, single=by_order)


def other():
    data = read(ROOT / "latent/latent.json")
    assert data["library"] == read(ROOT / "races/taef1/races.json")["library"]
    return {f"generated/{i*64+k}": ([col[k] for col in layer["counts"]], v)
            for i, layer in enumerate(data["current"]) for k, v in enumerate(layer["volume"])}


def obstruction():
    from pbqp_joint_cuts import cover, menus, obligations

    data = load()
    cases = read(CUTOFFS/"joint-lower.json")
    for menu, case in zip(menus(data), cases, strict=True):
        assert tuple(case["menu"]) == menu
        full = obligations(data, menu)
        subset = {g: full[g] for g in case["cases"]}
        # At most seven backups. The sum constraint is redundant here.
        solution, visited = cover(subset, 7*1473, individual=1473)
        assert solution is None
        print(menu, "repeated work at most 1473 per order fails in", visited, "states")


def report():
    lanes = read(CUTOFFS/"eviction.json")["lanes"]
    inputs = load()
    assert len(inputs) == 4224
    result = {"original": snapshot(inputs, lanes, training=True)}
    for name in ("taesd3", "taef1"):
        rows = {g: case for g, case in inputs.items() if g.startswith(name+"/")}
        result[name] = snapshot(rows, lanes, training=False)
    result["retrospective"] = snapshot(other(), lanes, training=False)
    return result


if __name__ == "__main__":
    obstruction()
    rows = report()
    if len(sys.argv) > 1:
        assert rows == read(Path(sys.argv[1]))
    else:
        Path("stops.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(rows["original"])
