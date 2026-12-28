"""Recompute the finite price horizon and distinguish transferable decisions."""

import json
from pathlib import Path
import sys

from layout_local_prices import study as local_certificates
from layout_price_horizon import study as horizons


def verify(calculate, path):
    actual = json.loads(json.dumps(calculate()))
    assert actual == json.loads(Path(path).read_bytes())
    return actual["profiles"]


if __name__ == "__main__":
    horizon_path, local_path = sys.argv[1:]
    profiles = verify(horizons, horizon_path)
    local = verify(local_certificates, local_path)
    assert profiles.keys() == local.keys()
    for name, result in profiles.items():
        assert set(result["required"]) == {"0", "1"}
        n = len(result["peak"])
        assert len(local[name]) == n-1
        size = 8 if "axis" in name else 4
        assert sum(result["required"].values()) == size**n
        releases = 0
        for j, row in enumerate(local[name], start=1):
            assert sum(row.values()) == size**j
            releases += row.get("release", 0) * size**(n-j)
            assert set(row) <= {"single", "release", "wait"}
        assert result["waiting"][0] - result["waiting"][1] >= releases
    print("Both endpoint calculations and all recorded per-prefix decisions agree.")
