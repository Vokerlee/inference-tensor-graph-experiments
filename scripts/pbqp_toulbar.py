"""Cross-check rounded PBQP costs with an independent cost-function solver."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


SOURCE = Path("reports/statistics/2026-12-27-pbqp-squares")
SITES = 9
EDGES = list(combinations(range(SITES), 2))


def solve(problem):
    import pytoulbar2

    values, ceiling = problem
    start = time.perf_counter_ns()
    sets = [([i], values[9*i:9*i+9]) for i in range(SITES)]
    for k, edge in enumerate(EDGES):
        sets.append((list(edge), values[81*(k+1):81*(k+2)]))
    shift = sum(min(cost) for _, cost in sets)
    upper = ceiling - shift + 1
    assert 0 < upper < 2**52
    model = pytoulbar2.CFN(ubinit=upper, resolution=0, seed=1, verbose=-1)
    for i in range(SITES):
        model.AddVariable(f"x{i}", list(range(SITES)))
    for scope, cost in sets:
        lower = min(cost)
        model.AddFunction(scope, [min(upper, v-lower) for v in cost])
    ready = time.perf_counter_ns()
    answer = model.Solve()
    end = time.perf_counter_ns()
    assert answer is not None
    x, normalized, _ = answer
    original = sum(values[i*9+x[i]] for i in range(SITES))
    for k, (i, j) in enumerate(EDGES):
        original += values[81*(k+1) + 9*x[i] + x[j]]
    assert original == normalized + shift
    return dict(cost=original, labels=x, setup_ns=ready-start, solve_ns=end-ready,
                constant=shift, strict_upper_bound=upper)


def main():
    report = {}
    for model in ("taesd3", "taef1"):
        data = np.load(SOURCE/model/"sample.npz")["records"]
        assert data.shape[0] == 33 and data.dtype == np.int64
        report[model] = rows = []
        for k, record in enumerate(data):
            digest = sha256(record[:2997].tobytes()).hexdigest()
            problem = (record[:2997].tolist(), int(record[3007]))
            # Deliberately give only the feasible descent cost, never
            # the archived exact optimum. Use a fresh process per graph.
            try:
                process = subprocess.run([sys.executable, "-B", __file__, "solve"],
                                         input=json.dumps(problem), capture_output=True,
                                         text=True, timeout=5)
                if process.returncode:
                    raise RuntimeError(process.stderr[-1500:] + process.stdout[-800:])
                outcome = json.loads(process.stdout.split("RESULT ")[-1].splitlines()[0])
                assert outcome["cost"] == int(record[3017])
                outcome["same_labels"] = outcome["labels"] == record[3018:3027].tolist()
            except subprocess.TimeoutExpired:
                outcome = {"timeout": True}
            rows.append(dict(index=k, hash=digest, **outcome))
            print(model, k, outcome.get("solve_ns", "timeout"), flush=True)
            Path("toulbar.json").write_text(json.dumps(report, indent=2)+"\n")
        solved = [r for r in rows if "cost" in r]
        print("completed", model, len(solved), "of", len(rows), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        print("RESULT", json.dumps(solve(json.load(sys.stdin))), flush=True)
