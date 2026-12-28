"""Compile and audit a byte table for the initial-message kernel dispatcher."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import struct

from layout_advice import Advice
from layout_advice_test import REPLAY, optima
from layout_lookahead import offline, transitions


INVALID = 255
HEADER = struct.Struct("<4sBBH")


class Decoder:
    """One byte for the selected kernel, one byte for the next local state."""

    def __init__(self, data):
        magic, self.depth, self.alphabet, self.count = HEADER.unpack_from(data)
        if magic != b"AD01":
            raise ValueError("unexpected dispatch format")
        self.offset = struct.unpack_from(f"<{self.depth+1}I", data, HEADER.size)
        if self.offset[-1] != len(data):
            raise ValueError("invalid dispatch size")
        self.data = data

    def step(self, i, state, symbol):
        if not (0 <= i < self.depth and 0 <= symbol < self.alphabet and state >= 0):
            raise ValueError("invalid dispatch input")
        index = self.offset[i] + 2 * (state * self.alphabet + symbol)
        if index+2 > self.offset[i+1]:
            raise ValueError("state outside layer")
        return self.data[index], self.data[index+1]

    def stream(self, masks, message):
        if not 0 <= message < self.count:
            raise ValueError("invalid message")
        state = message
        done = 0
        for i, mask in enumerate(masks):
            kernel, state = self.step(i, state, mask)
            if kernel == INVALID:
                raise ValueError("message not valid for this word")
            done += 1
            yield kernel
        if done != self.depth:
            raise ValueError("incomplete word")


def compile_image(policy):
    """Fold suffix-equivalent states. Keep initial message numbers unchanged."""
    size = len(policy.steps[0][policy.root])
    states = [(policy.root, policy.pool, policy.start, r) for r in range(policy.count)]
    layers = []
    for i in range(len(policy.steps)):
        children = {}
        rows = []
        for u, pool, p, rank in states:
            row = []
            for m in range(size):
                v, dst, flow, kernels = policy.advance(i, u, pool, m)
                if rank >= sum(flow[p]):
                    row.append((INVALID, None))
                    continue
                f = int(rank >= flow[p][0])
                r = rank + (flow[0][f] if p else 0) - (flow[p][0] if f else 0)
                assert 0 <= r < dst[f] and 0 <= kernels[p, f] < INVALID
                key = v, dst, f, r
                row.append((kernels[p, f], children.setdefault(key, len(children))))
            rows.append(row)
        layers.append(rows)
        states = list(children)
    remap = [0]*len(states)
    packed = []
    for i in reversed(range(len(layers))):
        distinct = {}
        new = []
        output = bytearray()
        for row in layers[i]:
            key = bytes(x for k, s in row for x in (k, 0 if s is None else remap[s]))
            if i == 0 or key not in distinct:
                distinct[key] = len(output) // (2*size)
                output.extend(key)
            new.append(distinct[key])
        assert max(new) < 256
        remap = new
        packed.append(output)
    header = HEADER.pack(b"AD01", len(layers), size, policy.count)
    offsets = [len(header)+4*(len(layers)+1)]
    for data in reversed(packed):
        offsets.append(offsets[-1]+len(data))
    return header + struct.pack(f"<{len(offsets)}I", *offsets) + b"".join(reversed(packed))


def audit(decoder, game):
    """Check all words using normalized optimal prices and all surviving ranks."""
    layers, end, start = game
    initial = tuple(0 if p == start else float("inf") for p in (0, 1))
    records = {(initial, tuple((start, msg) for msg in range(decoder.count))): 1}
    for i, layer in enumerate(layers):
        nxt = Counter()
        for (u, active), count in records.items():
            for m in range(decoder.alphabet):
                prices = [min((u[p]+c for p in (0, 1) for c, y, _ in layer[p][m] if y == f),
                              default=float("inf")) for f in (0, 1)]
                surviving = []
                for p, state in active:
                    kernel, new = decoder.step(i, state, m)
                    if kernel == INVALID:
                        continue
                    (price, f), = [(c, f) for c, f, k in layer[p][m] if k == kernel]
                    assert u[p] + price == prices[f]
                    surviving.append((f, new))
                assert surviving
                v = tuple(x-min(prices) for x in prices)
                nxt[v, tuple(sorted(surviving))] += count
        records = nxt
    for (u, survivors) in records:
        assert len(survivors) == 1
        f = survivors[0][0]
        assert u[f]+end[f] == min(x+y for x, y in zip(u, end))
    return sum(records.values())


def record(game, output=None):
    policy = Advice(game)
    image = compile_image(policy)
    decoder = Decoder(image)
    words = audit(decoder, game)
    witnesses = policy.witnesses()
    codes = set()
    for word in witnesses:
        msg = policy.encode(word)
        codes.add(msg)
        route = list(decoder.stream(iter(word), msg))
        assert route == [k for k, _ in policy.route(word, msg)]
        assert optima(game, word)[0] == offline(*game, word)[0]
    assert len(codes) == decoder.count
    if output is not None:
        output.write_bytes(image)
    return dict(words=words, bytes=len(image), messages=decoder.count,
                rows=[(b-a)//(2*decoder.alphabet)
                      for a, b in zip(decoder.offset, decoder.offset[1:])],
                sha256=sha256(image).hexdigest())


if __name__ == "__main__":
    import json
    import sys

    results = {}
    for path in sorted(REPLAY.glob("*-?-?.json")):
        name = path.stem
        source = json.loads(path.read_bytes())
        game = transitions(name.split("-")[0], source["rows"], source["final_ns"])[:3]
        results[name] = record(game)
        print(name, results[name]["bytes"], results[name]["rows"])
    assert len(results) == 8
    if len(sys.argv) > 1:
        assert json.loads(Path(sys.argv[1]).read_text()) == results
    else:
        Path("packed.json").write_text(json.dumps(results, indent=2)+"\n")
