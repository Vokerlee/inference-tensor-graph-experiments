"""Audit price visibility using independent state sets and explicit witnesses."""

import json
from pathlib import Path
import sys

from layout_cuts import extend
from layout_lookahead import extrema
from layout_price_mixtures import families, study


def check_witness(profiles, item):
    n = len(profiles[0][0])
    cut, k = item["cut"], item["visible"]
    assert len(item["prefix"]) == len(item["requests"]) == cut
    start, = {s for _, _, s in profiles}
    prices = (None, 0) if start else (0, None)
    for i, (source, m) in enumerate(zip(item["prefix"], item["requests"], strict=True)):
        prices = extend(profiles[source][0][i], prices, m)
    gap = prices[0]-prices[1]
    assert gap == item["gap"]
    x, y = item["suffixes"]
    assert len(x) == len(y) == n-cut and x[:k] == y[:k]
    answers = []
    for suffix in (x, y):
        layers = [profiles[q][0][i] for i, q in enumerate(suffix, start=cut)]
        lo, hi = extrema(layers, profiles[suffix[-1]][1])[0]
        assert [lo, hi] == item["ranges"][len(answers)]
        answers.append((1 if gap <= lo else 0) + (2 if gap >= hi else 0))
    a, b = answers
    assert (a or b) and not a & b
    assert answers == item["safe"]


def verify(explicit, packed):
    # Different paths can attain the same prefix cost difference.
    explicit = json.loads(Path(explicit).read_bytes())
    packed = json.loads(Path(packed).read_bytes())
    assert packed == json.loads(json.dumps(study()))
    assert explicit["enumerated_cases"] == packed["enumerated_cases"] == 120
    assert explicit["families"].keys() == packed["families"].keys()
    for name, group in families():
        old, new = (r["families"][name] for r in (explicit, packed))
        for field in ("depth", "gaps", "intervals", "sources"):
            assert old[field] == new[field]
        assert list(group) == new["sources"]
        required = {i: k-1 for i, k in enumerate(new["depth"], start=1) if k}
        for entry in (old, new):
            assert {w["cut"]: w["visible"] for w in entry["witnesses"]} == required
            for point in entry["witnesses"]:
                check_witness(list(group.values()), point)
    example = explicit["families"]["axis-later-2"]["witnesses"][0]
    assert example["requests"] == [0]*4 and example["gap"] == -99739
    assert example["ranges"] == [[-51226, 51066], [-105028, 92724]]
    assert example["safe"] == [1, 0]
    print("Both implementations agree on all horizons. All price conflicts verified.")


if __name__ == "__main__":
    verify(*sys.argv[1:])
