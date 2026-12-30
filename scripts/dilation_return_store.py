"""Check global price bounds, constructive placements and live product identities."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random

from shared_dilation import CHANNELS, TAPS, byte, decoded, static_pairs, window

SEED = 3185
# For each distance from the outer active square: A, B, C, onsite bonus.
PRICES = {
    3: [(0, None, None, 0), (1, 2, None, 0), (2, 1, 2, 0),
        (1, 1, 1, 1), (1, 1, 1, 1)],
    5: [(0, None, None, 0), (1, 4, None, 0), (2, 3, 4, 0),
        (2, 3, 3, 0), (2, 2, 2, 1)],
}


def check_prices():
    vertices = {}
    endpoints = defaultdict(list)
    for req in product((1, 2, 3), range(12), range(12)):
        rate, i, j = req
        taps = window(req, (12, 12))
        if len(taps) % 2:
            vertices[req] = min(i - 1, j - 1, 10 - i, 10 - j)
            for item in taps.items():
                endpoints[item].append(req)

    edges = [edge for requests in endpoints.values() for edge in combinations(requests, 2)]
    assert len(set(edges)) == len(edges)
    costs = {}
    for value, table in PRICES.items():
        local = {req: table[layer][req[0] - 1] for req, layer in vertices.items()}
        sites = {req[1:]: table[layer][3] for req, layer in vertices.items()}
        for a, b in edges:
            same = a[1:] == b[1:]
            bonus = sites[a[1:]] if same else 0
            assert local[a] + local[b] + bonus >= value - int(not same)
        costs[value] = sum(local.values()) + sum(sites.values())
    assert len(vertices) == 200 and costs == {3: 248, 5: 444}
    return dict(odd=len(vertices), eligible=len(edges), bounds=costs)


def quadrant(saved):
    """Directed cross-site paths in the upper left quadrant for 98 or 100."""
    edges = []
    for i, j in product(range(3, 6), repeat=2):
        if i == 3 or j == 3:
            edges.append(((3, i, j), (1, i - 2, j - 2)))
    relays = [((4, 5), (2, 5), (1, 5)), ((5, 4), (5, 2), (5, 1))]
    if saved == 98:
        relays.append(((4, 4), (2, 4), (1, 4)))
    else:
        relays.append(((4, 4), (4, 2), (4, 1)))
        edges.extend([((3, 5, 5), (1, 3, 5)), ((2, 3, 5), (1, 2, 4)),
                      ((2, 2, 4), (1, 1, 4))])
    for start, mid, stop in relays:
        edges.extend([((3, *start), (1, *mid)), ((2, *mid), (1, *stop))])
    return edges


def plan(saved):
    edges = []
    if saved in (98, 100):
        for flip_x, flip_y in product((False, True), repeat=2):
            for pair in quadrant(saved):
                edges.append(tuple((r, 11 - i if flip_x else i,
                                    11 - j if flip_y else j) for r, i, j in pair))
    if saved == 92:
        for i, j in product(range(3, 9), repeat=2):
            if i in (3, 8) or j in (3, 8):
                x = i + (-2 if i == 3 else 2) if i in (3, 8) else i
                y = j + (-2 if j == 3 else 2) if j in (3, 8) else j
                edges.append(((3, i, j), (1, x, y)))
    if saved in (92, 98):
        start = 4 if saved == 92 else 5
        for i in range(start, 12 - start):
            for j in range(start, 12 - start, 2):
                edges.append(((2, i, j), (3, i, j + 1)))

    taken = {q for pair in edges for q in pair}
    for i, j in product(range(2, 10), repeat=2):
        here = [(r, i, j) for r in (1, 2, 3) if r <= min(i, j, 11 - i, 11 - j)]
        free = [q for q in here if q not in taken]
        if len(free) >= 2:
            edges.append(tuple(free[:2]))
    assert len(edges) == saved
    return edges


def schedule(edges):
    """Visit a short child first. All remaining successors are disjoint paths."""
    children = defaultdict(list)
    incoming = set()
    for a, b in edges:
        if a[1:] != b[1:]:
            children[a[1:]].append(b[1:])
            assert b[1:] not in incoming
            incoming.add(b[1:])
    order = []

    def visit(site):
        order.append(site)
        for child in sorted(children[site], key=lambda q: (len(children[q]), q)):
            visit(child)

    for p in product(range(12), repeat=2):
        if p not in incoming:
            visit(p)
    assert len(set(order)) == len(order) == 144
    return order


def replay(d):
    side = 12 * d
    sites = list(product(range(side), repeat=2))
    rates = [d, 2 * d, 3 * d]
    rng = random.Random(SEED)
    pixels = {}
    for p in sites:
        raw = [rng.randint(-112, 112) for _ in range(CHANNELS)]
        if rng.randrange(4) == 0:
            raw[0] = 192
        step = 8 if max(map(abs, raw)) > 112 else 4
        pixels[p] = tuple(decoded(x, step) // 4 for x in raw)
        assert all(-16 <= x < 16 for x in pixels[p])
    weights = {u: [rng.randint(-7, 7) for _ in range(CHANNELS)] for u in TAPS}
    windows = {(r, *p): window((r, *p), (side, side)) for r, p in product(rates, sites)}

    def compute(item):
        u, site = item
        return sum(x * w for x, w in zip(pixels[site], weights[u]))

    reference = {q: 4 * sum(map(compute, taps.items())) for q, taps in windows.items()}
    independent = sum((len(taps) + 1) // 2 for taps in windows.values())
    assert independent == 1640 * d**2

    def execute(pairs, order):
        assert len(order) == len(set(order)) == len(sites)
        pos = {p: i for i, p in enumerate(order)}
        selected = {}
        reads, writes = defaultdict(list), defaultdict(list)
        local = defaultdict(list)
        for a, b in pairs:
            assert a not in selected and b not in selected and a[0] != b[0]
            assert len(windows[a]) % 2 == len(windows[b]) % 2 == 1
            tap, = set(windows[a].items()) & set(windows[b].items())
            selected[a] = selected[b] = tap
            if pos[a[1:]] > pos[b[1:]]:
                a, b = b, a
            if a[1:] == b[1:]:
                local[a[1:]].append((a, b))
            else:
                writes[a[1:]].append((a, b))
                reads[b[1:]].append(b)
        live = {}
        peak = sent = shifted = 0
        output = {}
        for site in order:
            shared = {q: live.pop(q) for q in reads[site]}
            for a, b in local[site]:
                shared[a] = shared[b] = compute(selected[a])
                sent += 1
            for a, b in writes[site]:
                assert b not in live
                shared[a] = live[b] = compute(selected[a])
                sent += 1
                shifted += 1
            peak = max(peak, len(live))
            for rate in rates:
                q = (rate, *site)
                terms = [compute(item) for item in windows[q].items() if item != selected.get(q)]
                partial = shared.get(q, 0)
                for k in range(0, len(terms), 2):
                    partial += sum(terms[k:k + 2])
                    sent += 1
                output[q] = 4 * partial
        assert not live and output == reference and sent + len(pairs) == independent
        return dict(issues=sent, saved=len(pairs), shifted=shifted, peak=peak)

    outputs = {}
    for count, transfers, cap in ((64, 0, 0), (92, 28, 1), (98, 46, 1), (100, 56, 2)):
        edges = plan(count)
        order = schedule(edges)
        pairs, sites_in_order = [], []
        for x, y in product(range(d), repeat=2):
            for a, b in edges:
                pairs.append(tuple((d * r, d * i + x, d * j + y)
                                   for r, i, j in (a, b)))
            sites_in_order.extend((d * i + x, d * j + y) for i, j in order)
        record = execute(pairs, sites_in_order)
        assert record["shifted"] == transfers * d**2 and record["peak"] == cap
        outputs[count] = record

    # Use one phase of the archived six-phase-per-axis construction at d=1.
    full = list(static_pairs((72, 72)))
    if d == 1:
        full = [tuple(tuple(v // 6 for v in q) for q in pair)
                for pair in full if all(v % 6 == 0 for v in pair[0][1:])]
    raster = execute(full, sites)
    assert raster["peak"] == 12 * d**2 + d and raster["saved"] == 100 * d**2
    data = bytes(byte(y) + 128 for y in reference.values())
    return dict(d=d, reference=independent, reference_bytes=sha256(data).hexdigest(),
                free=outputs, raster=raster)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the delivery checks")
    result = dict(seed=SEED, control=check_prices(), cases=[replay(1), replay(6)])
    Path("dilation-return-store.json").write_text(json.dumps(result, indent=2) + "\n")
