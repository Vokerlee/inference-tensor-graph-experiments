"""Exercise the small user-supplied instance, including protection and feedback."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

from layout_apply import compile_input


def main():
    demo = json.loads(Path("docs/layout-prices.json").read_text())
    out, _ = compile_input(demo, "demo", "10", [])
    assert [out[k]["price"] for k in ("fixed", "matched", "feedback")] == [7, 6, 7]
    assert out["matched"]["first_change"] == 1
    assert out["matched"]["reference_floor"] == 4
    protected, _ = compile_input(demo, "demo", "10", [1])
    assert protected["matched"]["price"] == 7
    try:
        compile_input(demo, "demo", "10", [2])
    except ValueError as exc:
        assert "incumbent" in str(exc)
    else:
        raise AssertionError("an incumbent change was accepted")

    # The second profile makes the first replacement cheaper than any
    # continuation. Its local kernels differ, but a common controller
    # must also meet the original profile's stricter condition.
    local = deepcopy(demo["profiles"]["demo"])
    local["layers"][0][1][-1] = 0
    local["layers"][0][0][-1] = 5
    local["layers"][0].append([0, 1, 0, 8, 2])
    data = dict(demo, profiles={"local": local})
    out, _ = compile_input(data, "local", "10", [])
    assert out["feedback"]["price"] == 4
    assert out["feedback"]["reference_floor"] == 6
    data["profiles"]["demo"] = demo["profiles"]["demo"]
    for bits in product("01", repeat=2):
        votes = "".join(bits)
        a, _ = compile_input(data, "local", votes, [])
        b, _ = compile_input(data, "demo", votes, [])
        assert a["feedback"]["masks"] == b["feedback"]["masks"] == b["fixed"]["masks"]
    del data["incumbent"]
    out, _ = compile_input(data, "demo", "10", [])
    assert tuple(out["incumbent"]) == (1, 1)


if __name__ == "__main__":
    main()
