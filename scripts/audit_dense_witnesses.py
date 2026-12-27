"""Check public polynomial witnesses without weights, NumPy or model downloads."""

import json
from pathlib import Path
import sys


def equations(point, h, w):
    (u, v), (s, t) = point
    return [u**i * v**(h + 1 - i) * s**j * t**(w + 1 - j)
            for i in reversed(range(h + 2)) for j in reversed(range(w + 2))]


def modular_rank(rows, prime):
    """The modular rank lower bounds rational rank."""
    columns = list(zip(*rows))
    basis = {}
    for column in columns:
        values = [x % prime for x in column]
        for j in range(len(values)):
            if not values[j]:
                continue
            if j not in basis:
                factor = pow(values[j], -1, prime)
                basis[j] = [x * factor % prime for x in values]
                break
            values = [(x - values[j] * y) % prime for x, y in zip(values, basis[j])]
    return len(basis)


def audit(path):
    report = json.loads(Path(path).read_text())
    checked = 0
    for group in ("development", "transfer"):
        for record in report[group]["layers"].values():
            proof = record["proof"]
            if "inconclusive" in proof:
                continue
            for key, cert in proof["certificates"].items():
                h, w = map(int, key.split("x"))
                matrix = [equations(p, h, w) for p in proof["survivors"]]
                assert len(matrix[0]) == cert["width"]
                assert max(modular_rank(matrix, p) for p in (1009, 1013)) == cert["rank"]
                if cert["rank"] < cert["width"]:
                    witness = cert["polynomial"]
                    assert any(witness.values())
                    assert all(sum(row[int(j)] * value for j, value in witness.items()) == 0
                               for row in matrix)
                checked += 1
    print(f"Checked {checked} independent modular ranks and available null witnesses")


if __name__ == "__main__":
    audit(sys.argv[1])
