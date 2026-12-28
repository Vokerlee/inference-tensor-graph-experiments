"""An instance-independent fallback for a fitted parallel PBQP schedule.

With eight workers the TAEF1 dedicated race with volume meets the
calibrated target. A fixed portfolio can omit the only efficient order
on an unseen input. Reserve cumulative service for every permutation at frame boundaries.
"""

from fractions import Fraction
import json
from pathlib import Path

from pbqp_cover import ROOT
from pbqp_tapes import obligations, pressure, read_cases, schedule


WORKERS = 8
ORDERS = 32


def reserve_bound(rows, ratio):
    """Price work beyond the service forced by the promise on unknown rows."""
    best = Fraction()
    item = {}
    for cut in (7306, 6470, 6824, 7014, 7160, 7400, 7540, 7870, 8090, 8438):
        reserve = cut//ratio
        possible = {}
        for graph, fixed, volume in rows:
            deadline = 2*min(fixed)
            options = {j: c-reserve for j, c in enumerate(fixed) if c <= deadline}
            if volume <= deadline:
                options[ORDERS] = volume
            marginal = min(options.values())-max(0, deadline-cut)
            if marginal > 0:
                possible[graph] = deadline, options

        def priority(g):
            d, opts = possible[g]
            return len(opts)/(min(opts.values())-max(0, d-cut))

        selected = {g: possible[g] for g in sorted(possible, key=priority)[:580]}
        if not selected:
            continue
        _, proof = pressure(selected, [cut])
        rate = (Fraction(sum(proof["weights"].values()), proof["scale"])+ORDERS*reserve)/cut
        if rate > best:
            item = proof
            best = rate
        if best > WORKERS:
            break
    return best, item


def build(rows, frame):
    # Seven worker rows remain after allocating one to the volume rule.
    raw = json.loads((ROOT / "schedules" / "tapes.json").read_text())
    portfolios = []
    for group in (("combined",), ("taesd3", "taef1")):
        portfolios.append(sorted({j for model in group
                                  for lane in raw[model]["tapes"] for _, _, j in lane}))
    for portfolio in portfolios:
        idle = set(range(ORDERS)).difference(portfolio)
        capacity = (WORKERS-1)*frame - len(idle)
        compressed = {}
        for graph, (deadline, options) in obligations(rows, Fraction(2)).items():
            frames = deadline//frame
            allowed = {k: options[j] for k, j in enumerate(portfolio)
                       if j in options and options[j] <= frame*frames}
            if not allowed:
                break
            compressed[graph] = frames, allowed
        else:
            solution = schedule(compressed, capacity, per_order=frame, capacity_limit=capacity,
                                protected=len(portfolio))
            if solution is not None:
                blocks, last = [], 0
                for end, amounts in solution[1]:
                    services = {j: end-last for j in sorted(idle)}
                    services.update({portfolio[k]: value for k, value in amounts.items()})
                    blocks.append((end, services))
                    last = end
                return (WORKERS-1)*frame, blocks
    return None


def main():
    rows = [r for _, data in read_cases() for r in data]
    lower = []
    for r in range(5, 12):
        rate, item = reserve_bound(rows, r) if r <= 7 else (0, None)
        if item:
            print("ratio", r, "necessary workers at least", rate, flush=True)
        if rate > WORKERS:
            lower.append(dict(ratio=r, **item))
            continue
        solution = build(rows, r)
        if solution is not None:
            capacity, batches = solution
            print("feasible", r, "slots", capacity, "intervals", len(batches))
            output = dict(workers=WORKERS, frame=r, batches=batches,
                          lower=lower[-1] if lower else None)
            Path("frames.json").write_text(json.dumps(output, indent=2)+"\n")
            return
    raise RuntimeError("no frame found within the stated range")


if __name__ == "__main__":
    main()
