"""Replay a cold square schedule from raw sites through the last signed byte."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify_dense_operands import MODEL, TRANSFER, coded_layers
from verify_square_return import OPPOSITE, SOURCE, UNEQUAL, WORD, correlate, dots, signed, transform

PAIRS = UNEQUAL + OPPOSITE
BATCH = 128
GROUPS = 128
TILES = GROUPS * BATCH
PERIOD = 8 * BATCH
START = 1 + 1024 + 128
FILL = START + 42
ISSUE = FILL + PERIOD
RETURN = ISSUE + 385
READ = RETURN + PERIOD
TAG_READ = READ + 15
STORE = READ + 19
END = STORE + 8 * (TILES - 1) + 4
ROOT = Path("reports/statistics")
PARENTS = {
    "grouped-banks": "8d1c340e8249e73387669bd0db07b125382972c4789e05553afc8f443fa5ff93",
    "square-return": "0781df613e95f0c76af7016f5eb439d992c115e1a06b8ad90b94fc23d54698ec",
    "weight-arrivals": "2ccb7301dcdbc8562d79e65055eba16dcad42ee51b4026b52cee6a0774b6dba1",
}


def archived(name):
    raw = (ROOT / f"2026-12-30-{name}" / f"{name}.json").read_bytes()
    assert sha256(raw).hexdigest() == PARENTS[name]
    return json.loads(raw)


def admission():
    ranks = archived("grouped-banks")
    widths = archived("square-return")
    signatures = {row["codes"] for row in ranks["individual"] if row["minimum"] == 126}
    assert ranks["omit_one"]["minimum"] == 1152
    assert len(signatures) == 10
    assert signatures == {row["codes"] for row in widths["banks"]}
    prefix = max(row["max_rates"][i] for row in widths["banks"] for i, _ in PAIRS)
    suffix = max(row["max_rates"][j] for row in widths["banks"] for _, j in PAIRS)
    assert 6 * prefix < 2**16 and 6 * suffix < 2**14
    assert 7 * prefix >= 2**16
    return dict(banks=len(signatures), prefix=6 * prefix, suffix=6 * suffix)


def raw_stream():
    # One single-access store for two input rows, plus one right latch per top row.
    memory = [None] * 258
    fetched = set()
    hits = Counter()
    for u in range(128):
        latches = [None, None]
        for v in range(128):
            for row in range(4):
                for part in range(2):
                    slot = (row % 2) * 129 + v + part
                    word = (2 * u + row) * 129 + v + part
                    if row < 2 and v and not part:
                        assert latches[row] == word
                        hits["latch"] += 1
                    elif (row < 2 and u) or (row >= 2 and v and not part):
                        assert memory[slot] == word
                        hits["bank"] += 1
                    else:
                        assert word not in fetched
                        fetched.add(word)
                        if row >= 2:
                            memory[slot] = word
                    if row < 2 and part:
                        latches[row] = word
    assert len(fetched) == 258 * 129
    assert sum(hits.values()) + len(fetched) == 8 * TILES
    return dict(fetches=len(fetched), hits=hits, words=len(memory) + 2)


def transpose(read_start):
    arg = [[None] * PERIOD for _ in range(2)]
    out = [[None] * PERIOD for _ in range(2)]
    pipe = {}
    tags = [None] * 512
    highest = pending = 0
    streams = (("fill", FILL, arg), ("issue", ISSUE, arg),
               ("return", RETURN, out), ("read", read_start, out))
    for tick in range(END):
        busy = set()
        for op, start, banks in streams:
            group, slot = divmod(tick - start, PERIOD)
            if not 0 <= group < GROUPS:
                continue
            bank = banks[group % 2]
            assert id(bank) not in busy, "bank conflict"
            busy.add(id(bank))
            if op in ("issue", "return"):
                panel, tile = divmod(slot, BATCH)
                slot = tile * 8 + panel
            label = (group, slot)
            if op in ("fill", "return"):
                assert bank[slot] is None
                if op == "return":
                    assert pipe.pop(tick) == label
                bank[slot] = label
            else:
                assert bank[slot] == label
                bank[slot] = None
                if op == "issue":
                    pipe[tick + RETURN - ISSUE] = label
        for op, start in (("write", START + 19), ("fetch", TAG_READ)):
            tile, offset = divmod(tick - start, 8)
            if offset or not 0 <= tile < TILES:
                continue
            assert id(tags) not in busy
            busy.add(id(tags))
            slot = tile % len(tags)
            if op == "write":
                assert tags[slot] is None
                tags[slot] = tile
                pending += 1
                highest = max(highest, pending)
            else:
                assert tags[slot] == tile
                tags[slot] = None
                pending -= 1
    assert not pipe and not pending
    assert all(value is None for banks in (arg, out) for bank in banks for value in bank)
    return highest


def service():
    # Cell margins at the extremes cover all rows, with the same skew on both links.
    for row in range(256):
        skew = row + int(row >= 128)
        for col in range(128):
            write = -128 + skew + 2 * col
            assert -129 + skew + col < write < skew + col
    assert ISSUE - 128 >= 1 + 1024
    assert 255 + 1 + 127 + 2 == RETURN - ISSUE
    assert END == 134715
    try:
        transpose(READ - 1)
    except AssertionError as error:
        assert str(error) == "bank conflict"
    else:
        raise AssertionError("early read was not rejected")
    tags = transpose(READ)
    arguments = 2 * PERIOD * 256 + 8 * 256 * 128 + 2 * 256 * 128 + 2 * 131072
    results = 2 * PERIOD * 512 + 131072
    shared = 258**2 * 128 + 256**2 * 128 + 8 * 256 * 128 + 128
    assert max(arguments, results) <= 2**21 and shared <= 2**26
    strip = min(row["ticks"] for row in archived("weight-arrivals")["results"])
    write_floor = (8 * TILES * 512 + 383) // 384
    assert END < TILES * 9 < strip < write_floor
    return dict(first_intake=START, first_fill=FILL, first_issue=ISSUE,
                first_return=RETURN, first_gather=READ, first_store=STORE, ticks=END,
                tags=tags, arguments=arguments, results=results, shared=shared,
                strip=strip, narrow_bank_floor=write_floor, narrow_converter_floor=16 * TILES)

def apply_inverse(values):
    # Three parallel strands over two ticks, each with a dependent result.
    # A strand forms plus or minus then combines with the corresponding endpoint.
    grid = values.transpose(1, 2, 0).reshape(BATCH, 128, 4, 4)
    horizontal = np.empty((BATCH, 128, 4, 2), dtype=np.int64)
    outputs = np.empty((BATCH, 128, 2, 2), dtype=np.int64)
    ready = set()
    schedule = (
        (("h", 0, 0), ("h", 1, 0), ("h", 2, 0)),
        (("h", 3, 0), ("h", 0, 1), ("h", 1, 1)),
        (("v", 0, 0), ("h", 2, 1), ("h", 3, 1)),
        (("v", 0, 1), ("v", 1, 0), ("v", 1, 1)),
    )
    for phase in schedule:
        assert len(phase) == 3
        for direction, line, side in phase:
            if direction == "h":
                row = grid[:, :, line, :]
            else:
                assert all((i, line) in ready for i in range(4))
                row = horizontal[:, :, :, line]
            if side == 0:
                value = (row[..., 1] + row[..., 2]) + (row[..., 0] << 1)
            else:
                value = (row[..., 1] - row[..., 2]) - (row[..., 3] << 1)
            if direction == "h":
                horizontal[:, :, line, side] = value
            else:
                outputs[:, :, side, line] = value
        ready.update((line, side) for direction, line, side in phase if direction == "h")
    assert not np.any(outputs % 4)
    return outputs // 4


def square_run():
    frozen = json.loads(SOURCE.read_text())["transfer"]
    url = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    name, _, _, weights, _ = next(coded_layers(url, frozen))
    assert name.endswith("3.resnets.0.conv2.weight")
    digest = sha256(weights.astype("i1").tobytes()).hexdigest()
    assert digest == frozen["layers"][name]["codes"]
    panels = transform(weights)
    rng = np.random.default_rng(20261230)
    limits = np.array([7, 14, 28, 48])
    row, col = np.indices((258, 258))
    peak = limits[(row // 16 + col // 16) % 4]
    image = rng.integers(-peak, peak + 1, size=(128, 258, 258), dtype=np.int16)
    image[0] = peak
    windows = np.lib.stride_tricks.sliding_window_view(image, (4, 4), axis=(1, 2))
    bias = np.arange(-64, 64, dtype=np.int64)[None, :, None, None]
    histogram = Counter()
    final = np.empty((256, 256, 128), dtype="i1")
    corrections = 0
    for u in range(GROUPS):
        tiles = windows[:, 2 * u, ::2].transpose(1, 0, 2, 3).astype(np.int64)
        magnitude = np.abs(tiles).max(axis=(1, 2, 3), keepdims=True)
        scale = np.where(magnitude <= 7, 1, np.where(magnitude <= 14, 2,
                         np.where(magnitude <= 28, 4, 8)))
        histogram.update(scale.ravel().tolist())
        coded = np.clip(np.rint(tiles / scale), -6, 6).astype(np.int64)
        assert np.all(7 * np.abs(coded * scale - tiles) <= magnitude)
        reference = correlate(coded, weights)
        values = dots(coded, panels)
        recovered = np.empty_like(values)
        for i, j in PAIRS:
            word = ((values[i] << 15) + values[j]) % WORD
            low = signed(word, 2**15)
            raw_high = word >> 15
            corrections += int(np.count_nonzero(signed(raw_high, 2**17) - values[i]))
            recovered[i] = signed(raw_high + (low < 0), 2**17)
            recovered[j] = low
        assert np.array_equal(recovered, values)
        spatial = apply_inverse(recovered)
        assert np.array_equal(spatial, reference)
        numerator = spatial * scale + bias
        quotient, rem = np.divmod(numerator, 128)
        up = (rem > 64) | ((rem == 64) & (quotient % 2 == 1))
        output = np.clip(quotient + up, -128, 127)
        expected = np.clip(np.rint((reference * scale + bias) / 128), -128, 127)
        assert np.array_equal(output, expected)
        final[2*u:2*u+2] = output.transpose(2, 0, 3, 1).reshape(2, 256, 128)
    assert corrections > 0 and len(histogram) == 4
    return dict(name=name, codes=digest, output=sha256(final.tobytes()).hexdigest(),
                scalars=final.size, scales=histogram, omitted_carry_mismatches=corrections)


if __name__ == "__main__":
    result = dict(admission=admission(), raw=raw_stream(), schedule=service(),
                  arithmetic=square_run(), sources=PARENTS)
    Path("square-service.json").write_text(json.dumps(result, indent=2) + "\n")
