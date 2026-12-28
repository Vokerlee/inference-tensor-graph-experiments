"""Synthesize a common preemptive backup schedule from PBQP expansion counts.

One dedicated worker runs the geometry order. The other workers share
one precomputed tape for every input. An order can be paused or moved
but cannot receive two expansions in the same round. Only the end of
the first proof interrupts the tape. Setup and migration take no rounds.
"""

from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import coo_array

from pbqp_cover import ROOT, make_graphs


def read_cases():
    records = {m: json.loads((ROOT / m / "races.json").read_text())
               for m in ("taesd3", "taef1")}
    assert records["taesd3"]["library"] == records["taef1"]["library"]
    for name, result in records.items():
        rows, _ = make_graphs(result)
        volume = [x for part in result["current"] for x in part["volume"]]
        yield name, [(f"{name}/{i}", costs, vol)
                     for i, (costs, vol) in enumerate(zip(rows, volume, strict=True))]


def obligations(rows, factor):
    needed = {}
    for graph, costs, volume in rows:
        deadline = int(factor * min(costs))
        if volume > deadline:
            needed[graph] = (deadline, {j: c for j, c in enumerate(costs)
                                        if c <= deadline})
    return needed


def pressure(needed, cuts=None):
    """Price graphs so one unit of service can cover at most one unit of price."""
    best = Fraction()
    proof = {}
    graphs = list(needed)
    for t in cuts or sorted(set(d for d, _ in needed.values())):
        groups = {}
        for i, (deadline, options) in enumerate(needed.values()):
            for j, steps in options.items():
                demand = max(0, steps-max(0, deadline-t))
                groups.setdefault(j, []).append((demand, i))
        limits, constraints = [], []
        for items in groups.values():
            mask = np.zeros(len(graphs))
            for demand, i in sorted(items):
                mask[i] = 1
                constraints.append(mask.copy())
                limits.append(demand)
        lp = linprog(-np.ones(len(graphs)), A_ub=constraints, b_ub=limits)
        assert lp.success
        scale = 1000
        weights = np.floor(np.maximum(0, lp.x)*scale+1e-6).astype(np.int64)
        assert np.all(np.array(constraints, dtype=np.int64) @ weights <=
                      np.array(limits, dtype=np.int64)*scale)
        rate = Fraction(int(sum(weights)), t*scale)
        if rate > best:
            best = rate
            proof = dict(cut=t, scale=scale,
                         weights={g: int(x) for g, x in zip(graphs, weights) if x})
    return (best.numerator + best.denominator - 1) // best.denominator, proof


def integral_blocks(times, ids, lanes, winners, per_order):
    """For the chosen winners reconstruct integer service by an interval flow."""
    source, sink = 0, 1
    intervals = {t: 2+i for i, t in enumerate(times)}
    ids_at_time = {(t, j): 2+len(times)+k
                   for k, (t, j) in enumerate(product(times, ids))}
    n = 2+len(times)+len(ids_at_time)
    arcs = {}
    previous = 0
    target = {j: 0 for j in ids}
    for t in times:
        arcs[intervals[t], sink] = lanes*(t-previous)
        for j in ids:
            node = ids_at_time[t, j]
            want = winners.get((t, j), 0)
            if want > target[j]:
                arcs[source, node] = want-target[j]
                target[j] = want
            arcs[node, intervals[t]] = per_order*(t-previous)
            if previous:
                arcs[node, ids_at_time[previous, j]] = per_order*times[-1]
        previous = t
    ii, jj = zip(*arcs)
    capacities = coo_array((list(arcs.values()), (ii, jj)), shape=(n, n))
    result = maximum_flow(capacities.tocsr(), source, sink)
    assert result.flow_value == sum(target.values())
    blocks = []
    for t in times:
        amounts = {j: int(result.flow[ids_at_time[t, j], intervals[t]]) for j in ids}
        blocks.append([t, {j: v for j, v in amounts.items() if v}])
    return blocks


def schedule(needed, minimum, *, per_order=1, capacity_limit=None, protected=0):
    """Use one cumulative service variable per useful order and deadline."""
    times = sorted(set(d for d, _ in needed.values()))
    ids = sorted(set(range(protected)) | {k for _, choices in needed.values() for k in choices})
    limits = [capacity_limit if capacity_limit is not None else len(ids)*per_order]
    service = {}
    matrix = []
    lo, hi = [], []

    def constrain(row, lower, upper):
        matrix.append(row)
        lo.append(lower)
        hi.append(upper)

    previous = 0
    for t in times:
        width = t - previous
        capacity = {0: -width}
        for j in ids:
            service[t, j] = col = len(limits)
            limits.append(t*per_order)
            diff = {col: 1}
            if previous:
                diff[service[previous, j]] = -1
            constrain(diff, 0, width*per_order)
            capacity.update(diff)
        constrain(capacity, -np.inf, 0)
        if protected:
            constrain({service[t, j]: 1 for j in ids}, 0, t*capacity_limit)
        previous = t

    indicators = []
    start = len(limits)
    for d, options in needed.values():
        assignment = {}
        for j, cost in options.items():
            bit = len(limits)
            limits.append(1)
            indicators.append((d, j, cost))
            assignment[bit] = 1
            constrain({service[d, j]: 1, bit: -cost}, 0, np.inf)
        constrain(assignment, 1, 1)

    a, b, values = zip(*((r, c, val) for r, row in enumerate(matrix)
                         for c, val in row.items()))
    coefficients = coo_array((values, (a, b)), shape=(len(matrix), len(limits)))
    objective = np.zeros(len(limits))
    objective[0] = 1
    integer = np.ones(len(limits))
    integer[1:start] = 0
    lb = np.zeros(len(limits))
    lb[0] = minimum
    if protected:
        for t in times:
            for j in range(protected):
                lb[service[t, j]] = t
    result = milp(objective, integrality=integer,
                  bounds=Bounds(lb, limits),
                  constraints=LinearConstraint(coefficients.tocsr(), lo, hi),
                  options={"time_limit": 12 if protected else 40, "mip_rel_gap": 0.0})
    if result.status == 2 and capacity_limit is not None:
        return None
    if result.x is None and protected and result.status == 1:
        print("No schedule before time limit", flush=True)
        return None
    if result.x is None:
        raise RuntimeError(result.message)
    lanes = round(result.x[0])
    winners = {(t, j): t for t in times for j in range(protected)}
    for value, (d, j, cost) in zip(result.x[start:], indicators, strict=True):
        if value > 0.5:
            winners[d, j] = max(winners.get((d, j), 0), cost)
    return lanes, integral_blocks(times, ids, lanes, winners, per_order)


def pack(blocks, lanes):
    # Wrap a contiguous order budget onto the next lane. Since the budget
    # fits in a lane, the two pieces cannot run at overlapping times.
    tapes = [[] for _ in range(lanes)]
    start = 0
    for deadline, amounts in blocks:
        width = deadline - start
        offset = 0
        for j, amount in sorted(amounts.items()):
            assert 0 < amount <= width
            while amount:
                lane, pos = divmod(offset, width)
                use = min(amount, width - pos)
                segment = [start + pos, start + pos + use, j]
                tape = tapes[lane]
                if tape and tape[-1][1] == segment[0] and tape[-1][2] == j:
                    tape[-1][1] = segment[1]
                else:
                    tape.append(segment)
                amount -= use
                offset += use
        start = deadline
    return tapes


def unrestricted_pressure(rows, anchor, protected):
    """Use a subset of deadlines to certify bounds even without a pinned lane."""
    best = Fraction()
    item = {}
    cuts = {anchor}
    if not protected:
        cuts.update({500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 20000, 40000})
    for t in sorted(cuts):
        candidates = {}
        for graph, fixed, volume in rows:
            costs = (*fixed, volume) if protected else fixed
            deadline = 2*min(fixed)
            options = {j: c for j, c in enumerate(costs) if c <= deadline}
            if min(options.values()) > deadline-t:
                candidates[graph] = deadline, options
        def priority(g):
            d, opts = candidates[g]
            return len(opts)*max(d, t)/min(d, t)
        selected = {g: candidates[g] for g in sorted(candidates, key=priority)[:420]}
        _, proof = pressure(selected, [t])
        rate = Fraction(sum(proof["weights"].values()), t*proof["scale"])
        if rate > best:
            best = rate
            item = proof
    item["lanes"] = (best.numerator+best.denominator-1)//best.denominator
    return item


def study(rows):
    needed = obligations(rows, Fraction(2))
    lower, proof = pressure(needed)
    count, blocks = schedule(needed, lower)
    tapes = pack(blocks, count)
    return dict(graphs=len(rows), exceptions=len(needed), lower=lower,
                certificate=proof, backups=count, tapes=tapes,
                free=unrestricted_pressure(rows, proof["cut"], True),
                fixed=unrestricted_pressure(rows, proof["cut"], False))


if __name__ == "__main__":
    cases = dict(read_cases())
    cases["combined"] = cases["taesd3"] + cases["taef1"]
    output = {}
    for label, inputs in cases.items():
        item = study(inputs)
        print(label, item["lower"], item["backups"], item["certificate"], flush=True)
        output[label] = item
    Path("tapes.json").write_text(json.dumps(output, indent=2) + "\n")
