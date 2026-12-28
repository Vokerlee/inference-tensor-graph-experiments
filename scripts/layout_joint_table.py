"""Compile a streaming mask-and-kernel decoder. A kernel identifies its mask."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_joint_stream import JointStream
from layout_lookahead import transitions


HEADER = struct.Struct("<4sBB")
INVALID = 255
ROOT = REPLAY.parent.parent / "2026-12-28-layout-dispatch/advice"


def compile_decoder(program):
    """Fold identical suffixes without accepting any unused code."""
    current = [(program.root, (program.base.start, 0))]
    rows = []
    for i, width in enumerate(program.packets):
        layer = []
        children = {}
        cache = {}
        for node, source in current:
            if node not in cache:
                record = {}
                for child, links in program.children(i, node):
                    for (p, r, value), dst, k in links:
                        record[p, r, value] = (k, child, dst)
                cache[node] = record
            row = []
            for value in range(1 << width):
                item = cache[node].get((*source, value))
                if item is None:
                    row.append((INVALID, None))
                else:
                    k, child, dst = item
                    assert 0 <= k < INVALID
                    pos = children.setdefault((child, dst), len(children))
                    row.append((k, pos))
            layer.append(row)
        current = list(children)
        rows.append(layer)
    remap = [0]*len(current)
    packed = []
    for layer in reversed(rows):
        distinct = {}
        new = []
        for row in layer:
            key = tuple((k, 0 if pos is None else remap[pos]) for k, pos in row)
            new.append(distinct.setdefault(key, len(distinct)))
        packed.append(list(distinct))
        remap = new
    packed.reverse()
    width = 1 if max(map(len, packed)) <= 256 else 2
    data = bytearray(HEADER.pack(b"JC01", len(rows), width))
    data.extend(bytes(program.packets))
    for layer in packed:
        for row in layer:
            for k, pos in row:
                data.append(k)
                data.extend(pos.to_bytes(width, "little"))
    return bytes(data), [len(layer) for layer in packed]


class Decoder:
    def __init__(self, data):
        magic, n, col = HEADER.unpack_from(data)
        if magic != b"JC01" or col not in (1, 2):
            raise ValueError("invalid format")
        self.lengths = data[HEADER.size:HEADER.size+n]
        self.data = data
        self.tables = []
        self.step = 1+col
        at = HEADER.size+n
        states = 1
        for width in self.lengths:
            self.tables.append((at, states))
            end = at+self.step*states*(1 << width)
            if end > len(data):
                raise ValueError("truncated layer")
            states = 1+max(int.from_bytes(data[t+1:t+self.step], "little")
                           for t in range(at, end, self.step))
            at = end
        if at != len(data) or len(self.lengths) != n or states != 1:
            raise ValueError("invalid length")

    def read(self, i, state, symbol):
        offset, states = self.tables[i]
        width = self.lengths[i]
        if not (0 <= state < states and 0 <= symbol < 1 << width):
            raise ValueError("invalid input")
        at = offset + self.step*((state << width)+symbol)
        k = self.data[at]
        return k, int.from_bytes(self.data[at+1:at+self.step], "little")

    def stream(self, bits):
        """Read exactly the permitted number of bits before emitting each kernel."""
        bits = iter(bits)
        state = 0
        for i, width in enumerate(self.lengths):
            symbol = 0
            for _ in range(width):
                bit = next(bits, None)
                if bit not in (0, 1):
                    raise ValueError("bad bitstream")
                symbol = 2*symbol + bit
            k, state = self.read(i, state, symbol)
            if k == INVALID:
                raise ValueError("unassigned packet")
            yield k


def audit(tables, decoder):
    """Count all accepted strings. Every path must use only tight transitions."""
    layers, end, start, mask, options = tables
    initial = tuple(0 if p == start else float("inf") for p in (0, 1))
    frontier = {(0, initial, start): 1}
    for i, layer in enumerate(layers):
        future = {}
        for (state, u, p), paths in frontier.items():
            for value in range(1 << decoder.lengths[i]):
                k, target = decoder.read(i, state, value)
                if k == INVALID:
                    continue
                m = mask(options[k])
                costs = [float("inf")]*2
                for a in range(2):
                    for c, f, _ in layer[a][m]:
                        costs[f] = min(costs[f], u[a]+c)
                (c, f), = [(c, f) for c, f, idx in layer[p][m] if idx == k]
                assert u[p]+c == costs[f]
                v = tuple(x-min(costs) for x in costs)
                key = target, v, f
                future[key] = future.get(key, 0)+paths
        frontier = future
    for (_, u, p) in frontier:
        assert u[p]+end[p] == min(x+y for x, y in zip(u, end))
    return sum(frontier.values())


def record(tables, profile, widths):
    game = tables[:3]
    policy = JointStream(Advice(game), widths)
    payload, counts = compile_decoder(policy)
    decoder = Decoder(payload)
    assert list(decoder.lengths) == list(widths)
    words = audit(tables, decoder)
    assert words == len(tables[0][0][0])**len(tables[0])
    records = json.loads((ROOT/"execution"/(profile+".json")).read_bytes())
    same = 0
    for item in records["records"]:
        word = tuple(map(int, item["word"]))
        code = policy.encode(word)
        seq = "".join(format(x, f"0{width}b") for x, width in zip(code, widths) if width)
        bits = iter(map(int, seq))
        picked = list(decoder.stream(bits))
        assert next(bits, None) is None
        assert tuple(tables[3](tables[4][k]) for k in picked) == word
        assert picked == [k for _, k, _ in policy.decode(code)]
        same += picked == item["emitted"]
    return dict(words=words, bytes=len(payload), counts=counts, digest=sha256(payload).hexdigest(),
                routes=len(records["records"]), same=same)


if __name__ == "__main__":
    reports = {}
    frontier = json.loads(Path(sys.argv[1]).read_bytes())
    for path in sorted(REPLAY.glob("*-?-?.json")):
        name = path.stem
        data = json.loads(path.read_bytes())
        tables = transitions(name.split("-")[0], data["rows"], data["final_ns"])
        row = frontier[name]["frontier"]
        results = []
        # Keep the least startup at each distinct overhead, measured in bits.
        for amount in sorted({x["extra"] for x in row}):
            candidate = next(x for x in row if x["extra"] == amount)
            result = record(tables, name, candidate["widths"])
            results.append(dict(extra=amount, early=candidate["early"], **result))
            print(name, "extra", amount, result["bytes"], "bytes", result["same"],
                  "matching routes out of", result["routes"])
        reports[name] = results
    if len(sys.argv) > 2:
        assert reports == json.loads(Path(sys.argv[2]).read_bytes())
    else:
        Path("joint-table.json").write_text(json.dumps(reports, indent=2)+"\n")
