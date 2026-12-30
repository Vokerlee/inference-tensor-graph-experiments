"""Bound the broadcast width of the archived Swin2SR convolution."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from heapq import heapify, heappop, heappush
from itertools import combinations
from pathlib import Path

import numpy as np

from broadcast_width import factor_table, primitive_codes

SOURCE = Path(__file__).resolve().parents[1] / "reports/statistics/2026-12-30-swin2sr-broadcast"
RESULT = Path("joint-broadcast.json")
SCALE = 1000
SLOTS = 320
LANES = 128
CHANNELS = 64
READERS = 256


def load_prices():
    previous = json.loads((SOURCE / "swin2sr-broadcast.json").read_text())
    raw = (SOURCE / "swin2sr-w4.i8").read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest == previous["source"]["codes_sha256"]
    weights = np.frombuffer(raw, dtype="i1").reshape(READERS, CHANNELS, 9)
    codes = primitive_codes(weights.astype(np.int64)).T
    active = np.count_nonzero(codes, axis=0).tolist()
    assert min(active) > 0
    limits = [SLOTS // n for n in active]

    table = factor_table()
    prices, degrees = [], []
    for row, record in zip(codes, previous["channels"], strict=True):
        factors = [set(table[pattern]) for pattern in row]
        counts = Counter(f for group in factors for f in group)
        charges = {f: Fraction(f[0] + f[1], count) for f, count in counts.items()}
        exact = [
            sum((charges[f] for f in group), Fraction())
            for group in factors
        ]
        degree = sum(a + b for a, b, _ in counts)
        assert sum(exact) == degree == record["degrees"]
        ticks = [int(price * SCALE) for price in exact]
        assert all((p > 0) == bool(code) for p, code in zip(ticks, row, strict=True))
        prices.append(ticks)
        degrees.append(degree)
    return digest, limits, degrees, prices


def minimum(prices, limits, threshold):
    """Integer lower charge. Zero price iff all selected filters are zero."""
    heap, increments = [], []
    for reader, (price, cap) in enumerate(zip(prices, limits, strict=True)):
        count = min(cap, threshold) if price else cap
        if count:
            heap.append((price, reader, count))
            increments.extend(price << level for level in range(count))

    # Check the ordering relaxation by constructing a prefix-feasible allocation.
    heapify(heap)
    total = 0
    for _ in range(LANES):
        if not heap:
            assert len(increments) < LANES
            return None
        cost, reader, remaining = heappop(heap)
        total += cost
        if remaining > 1:
            heappush(heap, (2 * cost, reader, remaining - 1))
    assert total == sum(sorted(increments)[:LANES])
    return total


def coloring(neighbors):
    """A proper coloring bounds every clique, including unknown feasible ones."""
    colors = {}
    while len(colors) < len(neighbors):
        forbidden = {
            v: {colors[u] for u in adj if u in colors}
            for v, adj in neighbors.items() if v not in colors
        }
        vertex = max(forbidden, key=lambda v: (len(forbidden[v]), len(neighbors[v]), -v))
        colors[vertex] = next(i for i in range(CHANNELS) if i not in forbidden[vertex])
    assert all(colors[v] != colors[u] for v, adj in neighbors.items() for u in adj)
    return [colors.get(v) for v in range(CHANNELS)]


def compatibility(prices, limits, threshold):
    budget = SCALE * 10 * (2**threshold - 1)
    singles = [minimum(row, limits, threshold) for row in prices]
    graph = {v: set() for v, cost in enumerate(singles) if cost is not None and cost <= budget}
    edges = []
    rejected = []
    for u, v in combinations(graph, 2):
        joint = [a + b for a, b in zip(prices[u], prices[v], strict=True)]
        cost = minimum(joint, limits, threshold)
        if cost is not None and cost <= 2 * budget:
            graph[u].add(v)
            graph[v].add(u)
            edges.append([u, v])
        elif cost is not None:
            rejected.append(cost)
    colors = coloring(graph)
    return {
        "threshold": threshold,
        "single_minima": singles,
        "single_budget": budget,
        "vertices": len(graph),
        "edges": edges,
        "least_finite_rejected_pair": min(rejected, default=None),
        "colors": colors,
        "color_count": len(set(colors) - {None}),
    }


def certify():
    digest, limits, degrees, prices = load_prices()
    graphs = [compatibility(prices, limits, t) for t in range(4)]
    slope = 181
    steps = [171, 161, 141, 101]
    for rank in range(SLOTS + 1):
        cap = min(4 * LANES, 10 * (2**rank - 1))
        assert cap <= 150 + slope * (rank - 4) + sum(steps[rank:])
    correction = sum(step * g["color_count"] for step, g in zip(steps, graphs, strict=True))
    available = 150 * CHANNELS + correction
    demand = sum(degrees)
    excess = demand - 2 * available
    threshold = 4 * CHANNELS - ((-excess) // (2 * slope))
    bound = min(SLOTS + 1, threshold)
    assert 2 * (available + slope * (bound - 1 - 4 * CHANNELS)) < demand
    return {
        "codes_sha256": digest,
        "max_test_width": SLOTS,
        "price_scale": SCALE,
        "reader_caps": limits,
        "channel_degrees": degrees,
        "graphs": graphs,
        "corrections": steps,
        "summary": {
            "vertices": [g["vertices"] for g in graphs],
            "edges": [len(g["edges"]) for g in graphs],
            "colors": [g["color_count"] for g in graphs],
            "correction": correction,
            "capacity_at_256_per_issue": available,
            "demand_per_site": demand,
            "width_lower_bound": bound,
            "excludes_256": bound > 256,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="verify a saved JSON certificate")
    args = parser.parse_args()
    certificate = certify()
    if args.replay:
        if certificate != json.loads(args.replay.read_text()):
            raise ValueError("joint assignment certificate mismatch")
    else:
        RESULT.write_text(json.dumps(certificate, separators=(",", ":")) + "\n")
    print(json.dumps(certificate["summary"]))


if __name__ == "__main__":
    main()
