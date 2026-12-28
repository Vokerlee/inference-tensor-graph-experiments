"""An incremental sender for 12-block ResMLP dispatch.

A transition consumes one three-bit precision request. Its offset names
a vector of (previous rank, packet value) pairs indexed by child rank.
No complete word or route has to be stored by the sender.
"""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_bounded import Bounded
from layout_joint_table import Decoder, ROOT, compile_decoder
from layout_lookahead import transitions
from layout_sender import flatten, read_times


HEADER = struct.Struct("<4sBBH")
EDGE = struct.Struct("<HH")


def image(program, horizon):
    """Deduplicate back links. A state ID denotes a layer and prefix type."""
    rows = bytearray()
    vectors = bytearray()
    offsets = {}
    states = [program.root]
    consumed = 0
    for i in range(len(program.packets)):
        future = {}
        consumed += len(states)
        for node in states:
            children = program.children(i, node)
            assert len(children) == 8
            for child, links in children:
                target = future.setdefault(child, consumed+len(future))
                pairs = [None]*sum(child[1])
                for (p, j, digit), dst, _ in links:
                    rank = flatten(dst, child[1])
                    assert pairs[rank] is None
                    pairs[rank] = bytes([flatten((p, j), node[1]), digit])
                key = b"".join(pairs)
                if key not in offsets:
                    offsets[key] = len(vectors)
                    vectors.extend(key)
                rows.extend(EDGE.pack(target, offsets[key]))
        states = list(future)
    return HEADER.pack(b"SP01", len(program.packets), horizon, consumed)+rows+vectors


class Source:
    def __init__(self, data):
        magic, self.n, self.h, count = HEADER.unpack_from(data)
        self.data = data
        self.links = HEADER.size+8*count*EDGE.size
        if magic != b"SP01" or len(data) <= self.links:
            raise ValueError("invalid sender image")

    def edge(self, state, request):
        at = HEADER.size+(8*state+request)*EDGE.size
        return EDGE.unpack_from(self.data, at)

    def back(self, offset, rank):
        at = self.links+offset+2*rank
        return self.data[at], self.data[at+1]

    def stream(self, masks):
        masks = iter(masks)
        state = 0
        recent = deque()
        for i in range(self.n):
            while len(recent) < min(self.h+1, self.n-i):
                mask = next(masks)
                if not 0 <= mask < 8:
                    raise ValueError("invalid precision request")
                state, offset = self.edge(state, mask)
                recent.append(offset)
            rank = 0
            for offset in reversed(recent):
                rank, packet = self.back(offset, rank)
            recent.popleft()
            yield packet

    def audit(self, program):
        """Check every packed link against its mathematical transition."""
        frontier = {program.root: 0}
        total = 0
        for i in range(self.n):
            below = {}
            for node, state in frontier.items():
                for m, (child, links) in enumerate(program.children(i, node)):
                    index, offset = self.edge(state, m)
                    assert below.setdefault(child, index) == index
                    for (p, j, value), dst, _ in links:
                        actual = self.back(offset, flatten(dst, child[1]))
                        assert actual == (flatten((p, j), node[1]), value)
                        total += 1
            frontier = below
        # The same partial packet prefix must result from every possible
        # rank once the sender has read h additional requests.
        for i, hist in read_times(program).items():
            assert not any(hist[int(i)+self.h+1:])
        return total


def compile_pair(tables, desc):
    base = Advice(tables[:3])
    if "penalty" in desc:
        from layout_clusters import Clustered

        program = Clustered(base, desc["widths"], desc["seed"], desc["penalty"])
    else:
        program = Bounded(base, desc["widths"], desc["horizon"], desc["strategy"])
    sender = Source(image(program, desc["horizon"]))
    receiver = Decoder(compile_decoder(program)[0])
    assert len(receiver.data) == desc["bytes"]
    return program, sender, receiver


def audit_profile(name, desc):
    data = json.loads((REPLAY/(name+".json")).read_bytes())
    tables = transitions("axis", data["rows"], data["final_ns"])
    program, sender, receiver = compile_pair(tables, desc)
    links = sender.audit(program)
    records = json.loads((ROOT/"execution"/(name+".json")).read_bytes())
    equal = 0
    for record in records["records"]:
        word = tuple(map(int, record["word"]))
        reads = []
        def observed():
            for value in word:
                reads.append(value)
                yield value
        stream = sender.stream(observed())
        expected = program.encode(word)
        state = 0
        route = []
        for i in range(sender.n):
            packet = next(stream)
            assert packet == expected[i]
            assert len(reads) == min(sender.n, i+1+sender.h)
            kernel, state = receiver.read(i, state, packet)
            assert tables[3](tables[4][kernel]) == word[i]
            route.append(kernel)
        equal += route == record["emitted"]
    return dict(sender_bytes=len(sender.data), receiver_bytes=len(receiver.data),
                sender_sha256=sha256(sender.data).hexdigest(),
                receiver_sha256=sha256(receiver.data).hexdigest(),
                links=links, routes=len(records["records"]), equal=equal)


def main():
    source = json.loads(Path(sys.argv[1]).read_bytes())
    report = {}
    for name, modes in source.items():
        report[name] = {key: audit_profile(name, desc) for key, desc in modes.items()}
        for key, row in report[name].items():
            print(name, key, row, flush=True)
    if len(sys.argv) > 2:
        assert report == json.loads(Path(sys.argv[2]).read_bytes())
    else:
        Path("source.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
