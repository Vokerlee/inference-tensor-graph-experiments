"""Replay a physical two-bank placement during a paired inverse."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

import verify_interval_return as prior
from verify_interval_return import BATCH, GROUPS, MOD, PERIOD, base, residue

PARENT = "93462542356d164dacd49adc86c0df32a84be686cb9656dc78c1a842117b519d"
CLOCKWISE = tuple(range(8))
REORDERED = (0, 1, 6, 2, 3, 7, 4, 5)
TWO = ("ab",) * 8
THREE = ("ab", "bs", "ab", "as", "bs", "as", "ab", "as")


def placement(pairs):
    """Location 0 in a shallow bank and locations 1,2 in a deeper one."""
    names = sorted(set("".join(pairs)))
    addresses = dict(zip(names, range(len(names))))
    initial = addresses.copy()
    trace = []
    for touched, following in zip(pairs, pairs[1:] + pairs[:1]):
        left, right = sorted(touched, key=addresses.get)
        assert addresses[left] == 0 and addresses[right] > 0
        before = addresses.copy()
        if left not in following:
            assert right in following
            addresses[left], addresses[right] = addresses[right], addresses[left]
        trace.append((before, addresses.copy()))
    assert initial == addresses
    return trace


@dataclass(frozen=True)
class Program:
    words: int
    order: tuple
    pairs: tuple
    send: tuple
    latency: int


EIGHT = Program(8, CLOCKWISE, TWO, tuple(range(1, 9)), 8)
SEVEN = Program(7, CLOCKWISE, TWO, (1, 2, 4, 5, 6, 7, 8), 10)
FIVE = Program(5, REORDERED, THREE, (2, 5, 6, 7, 8), 10)


def eight(i, x, y, state):
    if i == 0:
        return state["a"], dict(a=x, b=y)
    if i == 1:
        return state["a"], dict(a=state["b"] + x, b=y)
    if i == 7:
        return state["b"] + x, dict(a=state["a"] + y)
    if i % 2:
        return state["b"] + x, dict(b=y)
    return x, dict(b=state["b"] + y)


def seven(i, x, y, state):
    if i == 0:
        return state["a"], dict(a=x, b=y)
    b = state["b"]
    if i in (1, 5):
        return b + x, dict(b=y)
    a = state["a"]
    if i == 2:
        return a + x, dict(a=b + y - 2 * x, b=-2 * x)
    if i == 3:
        return None, dict(a=a + x, b=b + y)
    if i == 4:
        return a, dict(a=x, b=b + y)
    if i == 6:
        return a - x, dict(a=2 * x, b=b + y - 2 * x)
    return b + x, dict(a=a + y)


def five(i, x, y, state):
    if i == 0:
        return state["a"], dict(a=x, b=y)
    if i == 1:
        t = state["b"] + x
        return None, dict(b=t, s=y - t)
    if i == 2:
        a, b = state["a"], state["b"]
        return y - b - 2 * x, dict(a=a + b + x, b=2 * a + b)
    if i == 3:
        return None, dict(a=state["a"] + x, s=state["s"] + y - 2 * x)
    if i == 4:
        t = state["s"] + x
        return None, dict(b=state["b"] + y + t, s=t)
    if i == 5:
        a, s = state["a"], state["s"]
        return 2 * a + y + s, dict(a=-a - s, s=x - s)
    if i == 6:
        return state["a"] + x, dict(a=state["b"] + y)
    return state["a"] + x, dict(a=state["s"] + y)


UPDATES = {5: five, 7: seven, 8: eight}


def decode(words):
    if len(words) == 8:
        return prior.spatial(words, False)
    if len(words) == 7:
        g, a, r1, r2, b, r3, r0 = words
        y = (a + b + g + r0, a - b + r1, a + b + r2, a - b + r3)
    else:
        g, h, w, u, v = words
        y = (h + w, -w, u + w, g + v - w)
    ring = residue(np.stack([y[i] for i in (0, 1, 3, 2)], axis=-1))
    return np.where(ring > MOD // 2, ring - MOD, ring).reshape(BATCH, 128, 2, 2)


class Reads(dict):
    """Record actual logical dependencies, including a previous tail."""

    def __init__(self, values):
        super().__init__(values)
        self.used = set()

    def __getitem__(self, key):
        self.used.add(key)
        return super().__getitem__(key)


def accesses(program):
    # A dummy scalar in each live address suffices because control is static.
    result = []
    for i, (before, after) in enumerate(placement(program.pairs)):
        state = Reads(dict.fromkeys(program.pairs[i], 0))
        word, updates = UPDATES[program.words](i, 0, 0, state)
        assert set(updates) <= set(program.pairs[i])
        assert (word is not None) == (i == 0 or i in program.send)
        for key in before:
            assert before[key] == after[key] or key in updates
        reads = {key: before[key] for key in sorted(state.used)}
        writes = {key: after[key] for key in sorted(updates)}
        for addresses in (reads, writes):
            assert len({addr == 0 for addr in addresses.values()}) == len(addresses)
        result.append((reads, writes))
    return result

class Replay:
    def __init__(self, program):
        self.program = program
        self.trace = accesses(program)
        self.bank = {}
        self.digest = sha256()
        self.pending = []
        self.previous = None
        self.count = 0

    def close(self, tail):
        if self.previous is None:
            assert tail is None and not self.pending
            return
        assert tail is not None
        words = self.pending + [residue(tail)]
        assert len(words) == self.program.words
        reference, scale = self.previous
        matrix = decode(words)
        assert np.array_equal(matrix, reference)
        output = prior.restore(matrix, scale)
        self.digest.update(output.tobytes())
        self.count += output.size
        self.pending.clear()

    def run(self, panels, reference, scale):
        # One array represents 128 tile offsets in 128 output columns.
        for i, index in enumerate(self.program.order):
            reads, writes = self.trace[i]
            state = {}
            for key, address in reads.items():
                if i == 0 and self.previous is None:
                    state[key] = None
                else:
                    state[key] = self.bank.pop(address)
            x, y = panels[index]
            outgoing, updates = UPDATES[self.program.words](i, x, y, state)
            assert writes.keys() == updates.keys()
            for key, address in writes.items():
                assert address not in self.bank
                self.bank[address] = residue(updates[key])
            if i == 0:
                self.close(outgoing)
            elif outgoing is not None:
                self.pending.append(residue(outgoing))
        assert set(self.bank) == {0}
        self.previous = reference, scale

    def finish(self, frozen):
        self.close(self.bank.pop(0))
        assert not self.bank and self.count == frozen["scalars"]
        assert self.digest.hexdigest() == frozen["output"]
        return self.digest.hexdigest()


def replay(frozen):
    transfer = json.loads(prior.SOURCE.read_text())["transfer"]
    url = (f"https://huggingface.co/{prior.MODEL}/resolve/{prior.TRANSFER}/"
           "vae/diffusion_pytorch_model.safetensors")
    name, _, _, weights, _ = next(prior.coded_layers(url, transfer))
    assert name == frozen["name"]
    assert sha256(weights.astype("i1").tobytes()).hexdigest() == frozen["codes"]
    filters = prior.transform(weights)
    runs = [Replay(program) for program in (EIGHT, SEVEN, FIVE)]
    for patch, scale in prior.tiles():
        reference = prior.correlate(patch, weights)
        panels = tuple(prior.inputs(prior.dots(patch, filters)))
        for run in runs:
            run.run(panels, reference, scale)
    return dict(name=name, scalars=frozen["scalars"],
                outputs={run.program.words: run.finish(frozen) for run in runs})


def calendar(program, split=2, advance=0):
    """Single-port scratch banks and two independent result banks."""
    trace = accesses(program)
    steps = (8 * GROUPS + 1) * BATCH
    scratch = {}
    ready = {}
    tags = {}
    traffic = Counter()
    peak = Counter()
    gather = base.RETURN + program.latency + 9 * BATCH - advance
    store = gather + 19
    end = store + 8 * (base.TILES - 1) + 4
    written = 0
    peak_tags = 0
    for tick in range(base.START, end):
        busy = set()
        for kind, latency in (("read", 5), ("write", program.latency)):
            event = tick - base.RETURN - latency
            if not 0 <= event < steps:
                continue
            panel, row = divmod(event, BATCH)
            group, slot = divmod(panel, 8)
            addresses = trace[slot][int(kind == "write")]
            if (panel == 0 and kind == "read") or (group == GROUPS and kind == "write"):
                addresses = {}
            peak[kind] = max(peak[kind], len(addresses))
            for key, location in addresses.items():
                bank = (location == 0, row % split)
                assert bank not in busy, "scratch port"
                busy.add(bank)
                address = (location, row)
                if kind == "read":
                    owner = group if slot else group - 1
                    assert scratch.pop(address) == (owner, key)
                else:
                    assert address not in scratch
                    scratch[address] = (group, key)
                traffic[kind] += 1
            if kind == "write" and (slot or group) and (slot or 8) in program.send:
                owner = group if slot else group - 1
                offset = program.send.index(slot or 8)
                address = (owner % 2, row, offset)
                assert address not in ready
                ready[address] = owner
                busy.add(("out", owner % 2))
                written += 1
        group, within = divmod(tick - gather, PERIOD)
        tile, phase = divmod(within, 8)
        if 0 <= group < GROUPS and phase < program.words:
            assert ("out", group % 2) not in busy, "result port"
            assert ready.pop((group % 2, tile, phase)) == group
        put, a = divmod(tick - base.START - 19, 8)
        take, b = divmod(tick - gather - 15, 8)
        if a == 0 and 0 <= put < base.TILES:
            assert put % 512 not in tags
            tags[put % 512] = put
            assert b or not 0 <= take < base.TILES
        if b == 0 and 0 <= take < base.TILES:
            assert tags.pop(take % 512) == take
        peak_tags = max(peak_tags, len(tags))
    assert not scratch and not ready and not tags
    assert written == base.TILES * program.words
    assert peak["read"] == peak["write"] == 2
    private = len(placement(program.pairs)[0][0]) * BATCH * 256
    result = 2 * program.words * BATCH * 256
    return dict(trace=trace, panels=[prior.ORDER[j] for j in program.order],
                send=program.send, gather=gather, store=store, ticks=end, tags=peak_tags,
                scratch=private, result=result, storage=private + result + 131072,
                peak_bytes_per_direction=512, private_vectors=traffic,
                writes=written, link_bytes=256 * written,
                combined_bytes=256 * (2 * written + sum(traffic.values())))

def check():
    raw = (base.ROOT / "2026-12-31-interval-return/interval-return.json").read_bytes()
    assert sha256(raw).hexdigest() == PARENT
    archived = json.loads(raw)
    frozen = prior.original()["arithmetic"]
    assert archived["arithmetic"]["partial"] == frozen["output"]
    static = 0
    for assignment in product((0, 1), repeat=3):
        banks = dict(zip("abs", assignment))
        static += all(banks[x] != banks[y] for x, y in THREE)
    assert static == 0
    results = {}
    for program, touches in ((EIGHT, 10), (SEVEN, 13), (FIVE, 14)):
        path = calendar(program)
        assert path["private_vectors"] == dict.fromkeys(("read", "write"), touches * base.TILES)
        if program is EIGHT:
            assert path["ticks"] == archived["partial"]["ticks"]
            assert path["storage"] == archived["partial"]["storage"]
        else:
            assert path["ticks"] == 134853 < archived["strip_floor"]
        assert path["storage"] <= 2**21
        for changes, expected in ((dict(split=1), "scratch port"),
                                  (dict(advance=1), "result port")):
            try:
                calendar(program, **changes)
            except AssertionError as error:
                assert str(error) == expected
            else:
                raise AssertionError(expected)
        results[program.words] = path
    return dict(parent=PARENT, static_assignments=static, programs=results,
                arithmetic=replay(frozen))


if __name__ == "__main__":
    assert __debug__
    Path("banked-inverse.json").write_text(json.dumps(check(), indent=2) + "\n")
