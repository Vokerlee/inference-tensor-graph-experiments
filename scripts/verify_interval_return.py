"""Audit an ordered partial inverse and a full inverse on one cold layer."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import verify_square_service as base
from verify_dense_operands import MODEL, TRANSFER, coded_layers
from verify_square_return import SOURCE, WORD, correlate, dots, signed, transform

MOD = 65535
BATCH, GROUPS, PERIOD = base.BATCH, base.GROUPS, base.PERIOD
STEPS = GROUPS * PERIOD
FROZEN = "b627a6be9ed408543205f172ed279805544ab874e7a57c1b4bed10d879d96650"

# Coordinates in clockwise order. C_j is followed by the edge E_j.
ORDER = ((5, 0), (1, 2), (6, 3), (7, 11),
         (10, 15), (13, 14), (9, 12), (4, 8))
A = np.array([[2, 1, 1, 0], [0, 1, -1, -2]], dtype=np.int64)


def original():
    raw = (base.ROOT / "2026-12-30-square-service/square-service.json").read_bytes()
    assert sha256(raw).hexdigest() == FROZEN
    data = json.loads(raw)
    assert data["schedule"] == base.service()
    assert data["admission"] == base.admission()
    assert data["raw"] == base.raw_stream()
    assert sorted(ORDER) == sorted(base.PAIRS)
    return data


def rank(columns, prime):
    basis = {}
    for column in columns:
        v = column % prime
        for pivot, row in sorted(basis.items()):
            v = (v - v[pivot] * row) % prime
        nonzero = np.flatnonzero(v)
        if nonzero.size:
            i = int(nonzero[0])
            basis[i] = (v * pow(int(v[i]), -1, prime)) % prime
    return len(basis)


def interval_certificate():
    # The independent interface admits every pair of residues. It does
    # not impose the relations of a single input patch or the 17+15 split.
    columns = [np.outer(A[:, i], A[:, j]).ravel() for i in range(4) for j in range(4)]
    results = {}
    for name, order in (("original", base.PAIRS), ("clockwise", ORDER)):
        for prime in (3, 5, 17, 257):
            spans = {}
            for start in range(8):
                terms = []
                for stop in range(start + 1, 9):
                    terms.extend(columns[x] for x in order[stop - 1])
                    spans[start, stop] = rank(terms, prime)
            assert all(spans[i, i + 1] == 2 for i in range(8))
            prefix = max(spans[0, j] - j for j in range(1, 9))
            suffix = max(spans[i, 8] + i - 8 for i in range(8))
            inside = max(size - j + i for (i, j), size in spans.items())
            words = max(inside, prefix + suffix)
            assert words == (4 if name == "original" else 2)
            result = dict(first_two=spans[0, 2], last_two=spans[6, 8],
                          prefix=prefix, suffix=suffix, inside=inside, words=words)
            assert results.setdefault(name, result) == result
        # Exact byte ceiling for the two neighboring groups.
        lanes = BATCH * 128
        bits = (MOD ** (2 * words * lanes) - 1).bit_length() - words * 16 * lanes
        assert (bits + 7) // 8 == 2 * words * lanes
        result = results[name]
        result["byte_floor"] = (bits + 7) // 8
    return results


def residue(value):
    """Fold a signed sum of bounded words and normalize the second zero."""
    lo, hi = value & MOD, value >> 16
    folded = lo + hi
    folded = (folded & MOD) + (folded >> 16)
    return np.where(folded == MOD, 0, folded)


def divide(value, shift, rotate):
    value = residue(value)
    high = value >> shift
    return (high | ((value << (16 - shift)) & MOD)) if rotate else high


def decode_pair(pair):
    first, second = pair
    packed = ((first << 15) + second) % WORD
    low = signed(packed, 2**15)
    high = signed((packed >> 15) + (low < 0), 2**17)
    assert np.array_equal(high, first) and np.array_equal(low, second)
    return high, low


def inputs(values, rotate=True):
    """Emit center coefficients and oriented edge contributions in panel order."""
    for k, (i, j) in enumerate(ORDER):
        x, y = decode_pair((values[i], values[j]))
        corner, is_edge = divmod(k, 2)
        if is_edge:
            a = divide(x + y, 1, rotate)
            b = divide(x - y, 1, rotate)
            if corner in (2, 3):
                a, b = b, a
            if corner in (1, 2):
                a, b = residue(-a), residue(-b)
            yield a, b
        else:
            yield divide(x, 2, rotate), residue(-y if corner in (1, 3) else y)


def partial(panels, tail):
    """One word per panel after the startup bubble. State is (a,b)."""
    emitted = []
    a, b = tail, None
    for k, (x, y) in enumerate(panels):
        if k == 0:                   # emit last tile group, retain d0 and l0
            word, a, b = a, x, y
        elif k == 1:                 # close the first corner only at E3
            word, a, b = a, residue(b + x), y
        elif k % 2 == 0:             # send the next Hadamard coefficient
            word, b = x, residue(b + y)
        elif k < 7:
            word, b = residue(b + x), y
        else:
            word, a, b = residue(b + x), residue(a + y), None
        emitted.append(word)
    assert b is None
    return emitted, a


def full(panels, tail):
    """Four scratch words. Only finished pixel residues cross the port."""
    stream = iter(panels)
    d0, l0 = next(stream)
    old3, old0 = tail
    p0, q0 = next(stream)
    first = residue(l0 + p0)
    d1, l1 = next(stream)
    plus, minus = residue(d0 + d1), residue(d0 - d1)
    r0, r1 = residue(plus + first), residue(minus + q0 + l1)
    r2, r3 = minus, plus
    p1, q1 = next(stream)
    r1, r2 = residue(r1 + p1), residue(r2 + q1)
    d2, l2 = next(stream)
    r0, r1 = residue(r0 + d2), residue(r1 - d2)
    r2, r3 = residue(r2 + d2 + l2), residue(r3 - d2)
    p2, q2 = next(stream)
    r2, r3 = residue(r2 + p2), residue(r3 + q2)
    d3, l3 = next(stream)
    r0, r1 = residue(r0 + d3), residue(r1 + d3)
    r2, r3 = residue(r2 - d3), residue(r3 - d3 + l3)
    p3, q3 = next(stream)
    return [old3, old0, r1, r2], (residue(r3 + p3), residue(r0 + q3))


def spatial(words, complete):
    if complete:
        y1, y2, y3, y0 = words
    else:
        d0, d1, u1, d2, u2, d3, u3, u0 = words
        a, b = residue(d0 + d1), residue(d0 - d1)
        c, d = residue(d2 + d3), residue(d2 - d3)
        y0, y1 = residue(a + c + u0), residue(b - d + u1)
        y2, y3 = residue(b + d + u2), residue(a - c + u3)
    ring = np.stack((y0, y1, y3, y2), axis=-1)
    return np.where(ring > MOD // 2, ring - MOD, ring).reshape(BATCH, 128, 2, 2)


def restore(values, scale):
    bias = np.arange(-64, 64, dtype=np.int64)[None, :, None, None]
    quotient, rem = np.divmod(values * scale + bias, 128)
    up = (rem > 64) | ((rem == 64) & (quotient % 2 == 1))
    output = np.clip(quotient + up, -128, 127).astype(np.int8)
    return output.transpose(2, 0, 3, 1).reshape(2, 256, 128)


def tiles():
    # Identical generator and per-patch coding to the pinned square replay.
    rng = np.random.default_rng(20261230)
    row, col = np.indices((258, 258))
    peak = np.array([7, 14, 28, 48])[(row // 16 + col // 16) % 4]
    image = rng.integers(-peak, peak + 1, size=(128, 258, 258), dtype=np.int16)
    image[0] = peak
    windows = np.lib.stride_tricks.sliding_window_view(image, (4, 4), axis=(1, 2))
    for group in range(GROUPS):
        patch = windows[:, 2 * group, ::2].transpose(1, 0, 2, 3).astype(np.int64)
        magnitude = np.abs(patch).max(axis=(1, 2, 3), keepdims=True)
        scale = np.where(magnitude <= 7, 1, np.where(magnitude <= 14, 2,
                         np.where(magnitude <= 28, 4, 8)))
        coded = np.clip(np.rint(patch / scale), -6, 6).astype(np.int64)
        assert np.all(7 * np.abs(coded * scale - patch) <= magnitude)
        yield coded, scale


def replay(frozen):
    transfer = json.loads(SOURCE.read_text())["transfer"]
    url = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    name, _, _, weights, _ = next(coded_layers(url, transfer))
    assert name == frozen["name"]
    assert sha256(weights.astype("i1").tobytes()).hexdigest() == frozen["codes"]
    filters = transform(weights)
    tails = [None, (None, None), None]
    pending = [[], [], []]
    digests = [sha256() for _ in range(3)]
    previous = None
    wrong = 0
    peak = 0

    def finish(index, suffix):
        words = pending[index] + list(suffix)
        got = spatial(words, index == 1)
        reference, scale = previous
        output = restore(got, scale)
        if index != 2:
            assert np.array_equal(got, reference)
        digests[index].update(output.tobytes())
        return int(np.count_nonzero(output != restore(reference, scale)))

    for patch, scale in tiles():
        reference = correlate(patch, weights)
        peak = max(peak, int(np.abs(reference).max()))
        values = dots(patch, filters)
        for i, program in enumerate((partial, full, partial)):
            stream, tails[i] = program(inputs(values, rotate=i != 2), tails[i])
            cut = 2 if i == 1 else 1
            if previous is not None:
                wrong += finish(i, stream[:cut])
            else:
                assert all(x is None for x in stream[:cut])
            pending[i] = stream[cut:]
        previous = reference, scale
    for i, tail in enumerate(tails):
        wrong += finish(i, tail if i == 1 else (tail,))
    hashes = [d.hexdigest() for d in digests]
    assert hashes[:2] == [frozen["output"]] * 2
    assert hashes[2] != hashes[0] and 0 < wrong <= frozen["scalars"]
    return dict(name=name, scalar_count=frozen["scalars"], peak_spatial=peak,
                partial=hashes[0], full=hashes[1], ordinary_shift=hashes[2],
                ordinary_shift_wrong_bytes=wrong)


@dataclass(frozen=True)
class PathSpec:
    words: int       # register words per tile and output lane
    latency: int     # matrix return through modular folding and register write
    delay: int       # panels before the first useful word
    burst: int       # consecutive panels written by each tile group
    drain: int       # panels of the last group emitted after arrivals end


PARTIAL = PathSpec(2, 8, 1, 8, 1)
FULL = PathSpec(4, 10, 6, 4, 2)


def calendar(spec, banks=2, advance=0):
    # Input-side raw fetches, bank ownership, skew, weight swaps and issue
    # times were checked by original(). A permutation of panel IDs changes
    # addresses, never the number of transfers in a single-port bank.
    start = base.RETURN
    write = start + spec.latency + spec.delay * BATCH
    gather = write + spec.burst * BATCH - advance
    store = gather + 19
    end = store + 8 * (base.TILES - 1) + 4
    scratch = [None] * BATCH
    result = [[None] * (BATCH * spec.burst) for _ in range(2)]
    tags = [None] * 512
    live_tags = peak_tags = 0
    outputs = 0
    reads = writes = 0
    steps = STEPS + spec.drain * BATCH
    for tick in range(base.START, end):
        # A dense row read at +5, update at +8 or +10. An odd separation
        # and an even tile cohort give opposite bank numbers on every tick.
        read_bank = out_bank = None
        index = tick - start - 5
        if 0 <= index < steps:
            panel, row = divmod(index, BATCH)
            read_bank = row % banks
            assert scratch[row] == (panel - 1 if panel else None)
            scratch[row] = None
            reads += 1
        index = tick - start - spec.latency
        if 0 <= index < steps:
            panel, row = divmod(index, BATCH)
            assert row % banks != read_bank, "scratch port"
            assert scratch[row] is None
            if panel + 1 < GROUPS * 8 + spec.drain:
                scratch[row] = panel
            writes += 1
            group, slot = divmod(index - spec.delay * BATCH, PERIOD)
            if 0 <= group < GROUPS and slot < spec.burst * BATCH:
                out_bank = group % 2
                offset, tile = divmod(slot, BATCH)
                address = spec.burst * tile + offset
                assert result[out_bank][address] is None
                result[out_bank][address] = (group, tile, offset)
                outputs += 1
        group, slot = divmod(tick - gather, PERIOD)
        tile, phase = divmod(slot, 8)
        if 0 <= group < GROUPS and phase < spec.burst:
            assert out_bank != group % 2, "result port"
            address = tile * spec.burst + phase
            assert result[group % 2][address] == (group, tile, phase)
            result[group % 2][address] = None
        # Tile scale memory is a different single-port bank.
        put, a = divmod(tick - base.START - 19, 8)
        take, b = divmod(tick - gather - 15, 8)
        if a == 0 and 0 <= put < base.TILES:
            assert tags[put % 512] is None
            tags[put % 512] = put
            live_tags += 1
            assert b or not 0 <= take < base.TILES
        if b == 0 and 0 <= take < base.TILES:
            assert tags[take % 512] == take
            tags[take % 512] = None
            live_tags -= 1
        peak_tags = max(peak_tags, live_tags)
    assert all(x is None for x in scratch)
    assert all(x is None for bank in result for x in bank)
    assert live_tags == 0 and reads == writes == steps
    assert outputs == base.TILES * spec.burst
    # Two independent local RAMs. Reserve the prior 128 KiB for
    # latches, tags, pipeline registers, bias and output staging.
    state_bytes = BATCH * 128 * 2 * spec.words
    storage = 2 * BATCH * spec.burst * 256 + state_bytes + 131072
    assert storage <= 2**21
    return dict(first_write=write, first_gather=gather, first_store=store,
                tags=peak_tags, ticks=end, scratch=state_bytes, storage=storage,
                scratch_bytes_per_bank_tick=spec.words * 256,
                writes=outputs, link_bytes=outputs * 256, dense_scratch_steps=steps)


def fault_tests(spec):
    for arguments, reason in ((dict(banks=1), "scratch port"),
                              (dict(advance=1), "result port")):
        try:
            calendar(spec, **arguments)
        except AssertionError as error:
            assert str(error) == reason
        else:
            raise AssertionError(f"Expected failure at {reason}")


def check():
    prior = original()
    bounds = [6 * bank["max_spatial_rate"] for bank in base.archived("square-return")["banks"]]
    assert len(bounds) == 10 and max(bounds) <= MOD // 2
    partial_path, full_path = calendar(PARTIAL), calendar(FULL)
    for spec in (PARTIAL, FULL):
        fault_tests(spec)
    strip_floor = 9 * base.TILES
    assert partial_path["ticks"] == 134851 < full_path["ticks"] == 134981
    assert full_path["ticks"] < strip_floor < prior["schedule"]["strip"]
    return dict(source=FROZEN, spatial_bounds=bounds, intervals=interval_certificate(),
                partial=partial_path, full=full_path, strip_floor=strip_floor,
                raw_256_floor=2 * STEPS, serial_scratch_dense_floor=2 * STEPS,
                converter_128_floor=prior["schedule"]["narrow_converter_floor"],
                arithmetic=replay(prior["arithmetic"]))


if __name__ == "__main__":
    assert __debug__
    Path("interval-return.json").write_text(json.dumps(check(), indent=2) + "\n")
