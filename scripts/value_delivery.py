"""Exact delivery decisions for whole-head value projections."""

import argparse
import json
from functools import cache
from hashlib import sha256
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np


HEADS, ROWS, INPUTS, SLOTS = 14, 32, 448, 256
RADIUS = 255
RESIDUAL = 15
RESULT = "value-delivery.json"
OPERATOR = "value-delivery.i8"


def impacts(values, output):
    """Sum scalar peaks by head and input before any activation error."""
    return {
        "value": np.abs(values).sum(axis=1),
        "projected": np.abs(output @ values).sum(axis=1),
    }


def best_columns(row, count):
    return np.argsort(-row, kind="stable")[:count]


def retained_sum(rows):
    return sum(int(row[best_columns(row, SLOTS)].sum()) for row in rows)


def best_panels(cost):
    """Cover 14 heads by four groups. Choose the most valuable 256 inputs per group."""
    groups = {}
    for size in (2, 3, 4):
        for members in combinations(range(HEADS), size):
            mask = sum(1 << i for i in members)
            scores = cost[list(members)].sum(axis=0)
            chosen = best_columns(scores, SLOTS)
            groups[mask] = (int(scores[chosen].sum()), members, chosen)

    @cache
    def solve(remaining, panels):
        if not panels:
            assert remaining == 0
            return 0, (), 1
        heads = [h for h in range(HEADS) if remaining & (1 << h)]
        best, plan, ways = -1, (), 0
        # The next group must contain the first unused head.
        for size in (2, 3, 4):
            if not 2 * (panels - 1) <= len(heads) - size <= 4 * (panels - 1):
                continue
            for rest in combinations(heads[1:], size - 1):
                mask = (1 << heads[0]) + sum(1 << i for i in rest)
                saved, suffix, count = solve(remaining ^ mask, panels - 1)
                ways += count
                candidate = saved + groups[mask][0]
                if candidate > best:
                    best, plan = candidate, (mask,) + suffix
        return best, plan, ways

    saved, plan, ways = solve((1 << HEADS) - 1, 4)
    expected = factorial(14) // (factorial(4)**3 * factorial(3) * factorial(2))
    expected += factorial(14) // (factorial(4)**2 * factorial(3)**2 * factorial(2)**2)
    assert ways == expected
    free = retained_sum(cost)
    assert saved <= free
    selected = np.zeros_like(cost, dtype=bool)
    panels = []
    for mask in plan:
        _, members, chosen = groups[mask]
        selected[np.ix_(members, chosen)] = True
        panels.append({"heads": list(members), "columns": sorted(chosen.tolist())})
    assert np.all(selected.sum(axis=1) == SLOTS)
    assert int(cost[selected].sum()) == saved
    return selected, {
        "panels": panels,
        "partitions": ways,
        "best_loss": (int(cost.sum()) - saved) * RADIUS,
        "independent_head_floor": (int(cost.sum()) - free) * RADIUS,
    }


def two_of_four(values):
    blocks = values.reshape(HEADS, ROWS, -1, 4)
    cols = np.argsort(-np.abs(blocks), axis=-1, kind="stable")[..., :2]
    selected = np.zeros_like(blocks, dtype=bool)
    np.put_along_axis(selected, cols, True, axis=-1)
    assert np.all(selected.sum(axis=-1) == 2)
    return values * selected.reshape(values.shape)


def upgrade(gain):
    """Spend 32 spare bytes in whole quads of four values each."""
    quads = gain.sum(axis=0).reshape(-1, 4).sum(axis=1)
    best = [int(i) for i in best_columns(quads, 16) if quads[i] > 0]
    assert int(quads[best].sum()) == sum(sorted((int(g) for g in quads if g > 0), reverse=True)[:16])
    return sorted(best)


def operators(values, output):
    values = np.asarray(values, dtype=np.int64)
    output = np.asarray(output, dtype=np.int64)
    assert values.shape == (HEADS, ROWS, INPUTS)
    assert output.shape == (HEADS, INPUTS, ROWS)
    assert np.max(np.abs(values)) == 7 and np.max(np.abs(output)) == 127
    full = impacts(values, output)
    sparse = two_of_four(values)
    missing = impacts(values - sparse, output)
    data = {"common": {}, "upgrades": {}, "bounds": {}}
    exact = np.full(INPUTS, 8)
    arms = {"dense": (values, exact)}
    for reader in full:
        selected, record = best_panels(full[reader])
        data["common"][reader] = record
        arms["common_" + reader] = (values * selected[:, None, :], exact)
        data["upgrades"][reader] = upgrade(full[reader] - missing[reader])
    arms["routed4"] = (sparse, np.full(INPUTS, 4))
    for reader, quads in data["upgrades"].items():
        bits = np.full((INPUTS // 4, 4), 4)
        bits[quads] = 8
        assert bits.sum() <= 8 * SLOTS
        arms["mixed_" + reader] = (sparse, bits.reshape(-1))
    arms["routed8"] = (sparse, exact)

    for name, (delivered, bits) in arms.items():
        miss = impacts(values - delivered, output)
        radius = (1 << (8 - bits)) - 1
        data["bounds"][name] = {
            key: int((radius * full[key] + (RADIUS - radius) * miss[key]).sum())
            for key in full
        }
    data["normalizers"] = {key: RADIUS * int(table.sum()) for key, table in full.items()}
    for key in full:
        bounds = data["bounds"]
        assert bounds["dense"][key] == 0
        assert bounds["common_" + key][key] == data["common"][key]["best_loss"]
        assert bounds["mixed_" + key][key] <= min(bounds[arm][key] for arm in
                                                 ("routed4", "mixed_value", "mixed_projected"))
    retained = output @ values
    dropped = output @ (values - sparse)
    data["adverse_refinement"] = {
        "reader_head_input": int(np.count_nonzero(np.abs(dropped) > np.abs(retained))),
        "total": retained.size,
        "quad_sum": int(np.count_nonzero(
            (full["projected"] - missing["projected"]).sum(axis=0).reshape(-1, 4).sum(axis=1) < 0
        )),
    }
    # For one reader, construct a legal adversary in different tokens per head.
    # This evaluates the matrix outputs directly rather than adding absolute impacts.
    for name, (delivered, bits) in arms.items():
        radius = (1 << (8 - bits)) - 1
        omitted = output @ (values - delivered)
        readout = np.abs(retained) @ radius + np.abs(omitted) @ (RADIUS - radius)
        assert int(readout.sum()) == data["bounds"][name]["projected"]
        reader = int(readout.sum(axis=0).argmax())
        high = np.where(omitted[:, reader] >= 0, 1, -1) * (RADIUS - radius)
        low = np.where(retained[:, reader] >= 0, 1, -1) * radius
        token = high + low
        assert np.all((token + RADIUS) // (2 * (radius + 1)) * (2 * (radius + 1))
                      - RADIUS + radius == high)
        error = 0
        for h in range(HEADS):
            delta = values[h] @ token[h] - delivered[h] @ high[h]
            error += int(output[h, reader] @ delta)
        assert error == int(readout[:, reader].sum())
    return data, arms


def certify(raw):
    matrices = np.frombuffer(raw, dtype="i1").reshape(2, 2, HEADS, ROWS, INPUTS)
    blocks = [operators(v, p.transpose(0, 2, 1))[0] for v, p in matrices]
    decisions = {
        key: [b["bounds"]["routed4"][key] < b["common"][key]["best_loss"] for b in blocks]
        for key in ("value", "projected")
    }
    return {
        "weights_sha256": sha256(raw).hexdigest(),
        "blocks": blocks,
        "routed4_wins": decisions,
        "predictions": {
            "wins_both_value": all(decisions["value"]),
            "strict_win_missing_after_projection": not all(decisions["projected"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    saved = json.loads((args.archive / RESULT).read_text())
    actual = certify((args.archive / OPERATOR).read_bytes())
    if actual != saved["certificate"]:
        raise ValueError("integer certificate changed")
    print(actual["routed4_wins"])


if __name__ == "__main__":
    main()
