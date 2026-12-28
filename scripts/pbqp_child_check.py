"""Audit the fixed-order child oracle on the compact development sets."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path("reports/statistics/2026-12-28-pbqp-geometry")


def check(name, values):
    sample = ROOT/"compact"/name/"sample.npz"
    assert sha256(sample.read_bytes()).hexdigest() == values["sample"]
    base, proof = values["usual"], values["minimum"]
    changed = values["improved"]
    assert len(base) == len(proof) == len(changed) == 33
    for actual, lower in zip(base, proof, strict=True):
        assert len(actual) == len(lower) == 33
        for a, b, delta in zip(actual, lower, changed, strict=True):
            assert 0 < b <= a and (b == a or delta)
    total = sum(map(sum, base[:-1]))
    core = sum(map(sum, proof[:-1]))
    fixed = min(map(sum, proof[:-1]))
    hindsight = sum(map(min, zip(*proof[:-1], strict=True)))
    assert hindsight <= fixed and sum(base[-1]) < fixed
    print(name, "physical", sum(base[0]), sum(proof[0]), "volume", sum(base[-1]), sum(proof[-1]))
    print("best fixed with optimal labels", fixed, "per graph", hindsight,
          "mandatory / actual", core, total, "fraction", round(core/total, 6))


if __name__ == "__main__":
    data = json.loads((ROOT/"races/children/work.json").read_bytes())
    for model in ("taesd3", "taef1"):
        check(model, data[model])
