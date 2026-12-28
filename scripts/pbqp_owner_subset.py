"""Find small witnesses by extending the subset only at violated deadlines."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
from time import monotonic

from pbqp_owner_check import cases
from pbqp_pinned import schedule
from pbqp_owner_proof import ROOT
from pbqp_ownership import finish
from pbqp_tape_check import load


def prove(data, names, price):
    group = cases({name: data[name] for name in names}, price)
    lines = [f"4 {len(group)}"]
    for due, _, entries in group:
        lines.append(f"{due} {len(entries)} " + " ".join(f"{j} {w}" for j, w in entries))
    try:
        job = subprocess.run(["./proof"], input="\n".join(lines)+"\n", text=True,
                             capture_output=True, check=True, timeout=9)
    except subprocess.TimeoutExpired:
        return False
    if not job.stdout.startswith("excluded "):
        return False
    print("verified", len(group), job.stdout[:32], flush=True)
    return True


def extend(data, start, price, rule):
    selected = set(start)
    before = monotonic()
    largest = max(min(w) for w, v in data.values())
    strict = price - Fraction(1, largest*price.denominator)
    while monotonic()-before < 42:
        rows = {g: data[g] for g in sorted(selected)}
        # For m <= largest, floor(strict*m) equals ceil(price*m)-1.
        run = schedule(rows, 4, numerator=strict.numerator,
                       denominator=strict.denominator, first_only=True)
        if "lanes" not in run:
            if run["status"] == "INFEASIBLE" and prove(data, selected, price):
                return selected
            return
        plan = run["lanes"]
        failures = []
        for g, (w, v) in data.items():
            first = finish(w, v, plan)
            m = min(w)
            if first >= price*m:
                t = (m*price.numerator-1)//price.denominator
                failures.append((t, sum(x <= t for x in w), Fraction(first, m), g))
        print(len(rows), len(failures), flush=True)
        if not failures:
            raise RuntimeError("The proposed lower bound is false")
        assert not any(g in selected for _, _, _, g in failures)
        pick = min(failures, key=rule)
        selected.add(pick[-1])


def main():
    data = load()
    lower = json.loads((ROOT/"lower-5.json").read_bytes())
    price = Fraction(json.loads((ROOT/"owner-5.json").read_bytes())["ratio"])
    for rule in (lambda x: (x[1], -x[2]), lambda x: (x[1], x[0]), lambda x: -x[2]):
        solution = extend(data, lower["graphs"], price, rule)
        if solution:
            result = dict(lower=str(price), graphs=sorted(solution))
            Path("lower-5.json").write_text(json.dumps(result, indent=2)+"\n")
            return
    initial = Fraction(lower["lower"])
    assert prove(data, lower["graphs"], initial)
    print("Retaining the original lower bound", initial, flush=True)
    Path("lower-5.json").write_text(json.dumps(lower, indent=2)+"\n")


if __name__ == "__main__":
    main()
