"""Check both sides of the worker-local bounds without the integer solver."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess

from pbqp_owner_check import cases, check
from pbqp_tape_check import load


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry/races/schedules/ownership")


def exclude(workers, inputs, ratio):
    rows = cases(inputs, ratio)
    assert len(rows) <= len(inputs)
    lines = [f"{workers-1} {len(rows)}"]
    for due, _, entries in rows:
        lines.append(f"{due} {len(entries)} " + " ".join(f"{j} {w}" for j, w in entries))
    output = subprocess.run(["./proof"], input="\n".join(lines)+"\n", text=True,
                            capture_output=True, check=True, timeout=180)
    status, count, *core = output.stdout.split()
    assert status == "excluded"
    print(workers, ratio, len(inputs), count, len(core), flush=True)
    return {rows[int(i)][1]: inputs[rows[int(i)][1]] for i in core}


def verify(workers):
    data = load()
    assert len(data) == 4224
    upper = json.loads((ROOT/f"owner-{workers}.json").read_bytes())
    lower = json.loads((ROOT/f"lower-{workers}.json").read_bytes())
    lanes = upper["lanes"]
    assert len(lanes) == workers-1
    achieved = check(data, lanes)
    bound = Fraction(lower["lower"])
    assert achieved == Fraction(upper["ratio"]) >= bound
    if workers == 4:
        assert achieved == bound
    group = {name: data[name] for name in lower["graphs"]}
    assert len(group) == len(lower["graphs"])
    exclude(workers, group, bound)


if __name__ == "__main__":
    for p in (4, 5, 6):
        verify(p)
