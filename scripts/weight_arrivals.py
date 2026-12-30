"""Replay the source port, direct-mapped raw ring and weight store.

The consumer clocks and required vector identities are fixed by the
parent. Word indices are verification labels. Physical addresses use
sequential placement, per-class counters and a two-bit replay tag.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from conditioned_image import READY, SIDE, STORE, WIDTH, sample
from strip_service import BATCH, CHANNELS, GROUPS, ISSUE, ISSUES, MIB, PAIRS, START

ROOT = Path("reports/statistics/2026-12-30-conditioned-image")
DIGEST = "5fce2a5404b77137e4e8ab01fd9f5ceb90b7b72602f7c47f98bd7cb37465e01f"
WORDS = ISSUES * BATCH
LEAD = READY + ISSUE - BATCH
FIXED = START - WORDS
RING = 3 * (WIDTH // 2)
CONTROL_BYTES = 2048
DEADLINE = 152960


def operand_words():
    """Follow horizontal strip order. Reuse raw entries before converting."""
    for row in range(SIDE):
        for strip in range(SIDE // 4):
            for dy in range(3):
                for dx in range(3):
                    yield (row + dy) * (WIDTH // 2) + 2 * strip + dx


def ring_hits():
    ring = [None] * RING
    seen = set()
    hits = []
    for address in operand_words():
        slot = address % RING
        hit = ring[slot] == address
        assert hit == (address in seen)
        if not hit:
            ring[slot] = address
            seen.add(address)
        hits.append(hit)
    assert len(seen) == WIDTH * WIDTH // 2
    assert len(hits) == PAIRS * ISSUES
    return hits


def labels():
    """Force steps four and eight using raw-row markers at the private site."""
    runs = [0] + [1 - j % 2 for j in range(85) for _ in range(3)] + [0]
    target = runs[:SIDE]
    # Minimize over all output windows using each raw row.
    sources = [min(target[max(0, r - 2):r + 1]) for r in range(WIDTH)]
    markers = [(22, 4), (48, 0)]
    chosen = []
    for r in range(SIDE):
        raw = [v for i in sources[r:r + 3] for v in markers[i]]
        peak = max(raw)
        allowed = []
        for g in (1, 2, 4, 8):
            # Test floor two and relative term P / 7 by integer comparison.
            worst = max(abs(x - g * min(6, round(x / g))) for x in raw)
            if 7 * worst <= max(14, peak):
                allowed.append(g)
        assert allowed == [4 << target[r]]
        chosen.append(allowed[0])
    counts = [len(set(chosen[i:i + 3])) for i in range(SIDE - 2)]
    assert max(counts) <= 2
    return chosen


def match(sequence):
    pending, count = {}, 0
    for i, g in enumerate(sequence):
        if i - pending.get(g, -3) <= 2:
            count += 1
            del pending[g]
        else:
            pending[g] = i
    return count


def controls():
    forced = match(labels())
    assert forced == 85
    original = 0
    for j in range(SIDE // 4):
        sequence = []
        for row in range(SIDE):
            peak = max(abs(sample(r, c))
                       for r in range(row, row + 3)
                       for c in range(4 * j, 4 * j + 6))
            sequence.append(next(g for g in (1, 2, 4, 8) if peak <= 7 * g))
        assert len(set(sequence)) == 1
        original += match(sequence)
    assert original == PAIRS
    cost = 10 * SIDE * (SIDE // 4) - 2 * forced * (SIDE // 4)
    assert cost == DEADLINE
    return dict(pairs_on_original=original, worst_pairs_per_column=forced,
                worst_issues=cost)


def vector(slot):
    """Two symbolic 128-byte halves of the transformed weight column."""
    point, offset = divmod(slot, 3 * CHANNELS)
    panel, col = divmod(offset, CHANNELS)
    left, right = ((0, 1), (1, 2), (0, 2))[panel]
    return (point, col, left), (point, col, right)


@dataclass(frozen=True)
class Schedule:
    label: str
    small: int = 0
    bypass: bool = False
    halves: bool = False
    retain: bool = True

def select_late(s, hits, size):
    """Choose missing words, one fill on each selected source opportunity."""
    early = sum(hits[:LEAD])
    if s.halves or not s.retain:
        return max(size - early, 0), {}
    first_pass = hits[LEAD:LEAD + size]
    usable = first_pass if s.bypass else first_pass[:-1]
    limit = size if s.bypass else 2 * s.small
    preload = max(0, size - early - min(limit, sum(usable)))
    tail = max(0, size - preload - early)
    service = [j for j, free in enumerate(usable) if free][:tail]
    # A bypass sends the word straight through. Without it, write the
    # word needed on the next chosen tick, ending with the last input.
    needed = service if s.bypass else (service[1:] + [size - 1])[:tail]
    return preload, dict(zip(service, needed, strict=True))


def class_map(late, bypass):
    """0 is preloaded. 1 and 2 alternate between small and large storage."""
    classes = [0] * WORDS
    for j, target in enumerate(late.values()):
        classes[target] = 2 if bypass else 1 + j % 2
    return classes


def lookup_halves(slot):
    base, j = divmod(slot, 3 * CHANNELS)
    panel, col = divmod(j, CHANNELS)
    first = base * 2 * CHANNELS + col
    return first + CHANNELS * (panel == 1), first + CHANNELS * (panel != 0)


def replay(s, actual_hits, memory):
    hits = actual_hits if s.retain else [False] * len(actual_hits)
    indices = [i for i in range(WORDS) if not s.halves or i // CHANNELS % 3 != 2]
    size = len(indices)
    preload, late = select_late(s, hits, size)
    classes = class_map(late, s.bypass)
    initial = [i for i in indices if classes[i] == 0]
    assert len(late) + len(initial) == size
    assert classes.count(1) == s.small
    # Write-once regions within the two banks. Read each region in
    # order on every sweep, using the class recorded on the first pass.
    banks = [[], [], []]
    tags = []
    capacity = (size - s.small, s.small)
    fills = early = both = forwards = 0
    assert LEAD + GROUPS * WORDS < len(hits) + STORE
    for t in range(-preload, max(len(hits), LEAD + GROUPS * WORDS)):
        source = int(0 <= t < len(hits) and not hits[t])
        if t < LEAD:
            if not source and early < len(initial):
                banks[0].append(vector(initial[early]))
                early += 1
            continue
        visit, slot = divmod(t - LEAD, WORDS)
        if visit >= GROUPS:
            continue
        if slot == 0:
            cursors = [0, 0, 0]
        if visit == 0:
            tags.append(classes[slot])
        kind = tags[slot]
        expected = vector(slot)
        write = late.get(slot) if visit == 0 else None
        if s.halves:
            assert write is None and len(banks[0]) == size
            left, right = lookup_halves(slot)
            issued = banks[0][left][0], banks[0][right][1]
        elif write == slot:
            assert s.bypass and kind == 2
            issued = vector(write)
            forwards += 1
        else:
            issued = banks[kind][cursors[kind]]
        assert issued == expected
        cursors[kind] += 1
        if write is not None:
            source += 1
            new = classes[write]
            if not s.bypass:
                assert write > slot and (new == 1) != (kind == 1)
                both += 1
            banks[new].append(vector(write))
            fills += 1
        assert source <= 1
    assert early == len(initial) and fills == len(late)
    assert (len(banks[0]) + len(banks[2]), len(banks[1])) == capacity
    assert len(tags) * 2 <= CONTROL_BYTES * 8
    byte_change = (size - WORDS) * 256
    args = memory["arguments"] + CONTROL_BYTES + byte_change
    common = memory["common"] + byte_change
    assert args < 2 * MIB and common <= 64 * MIB
    finish = FIXED + preload + (PAIRS - 1) * ISSUES + STORE + 8
    return dict(case=s.label, delay=preload, words=size, before_read=early,
                small_bank=s.small, simultaneous=both, forwarded=forwards,
                injections=GROUPS * WORDS, ticks=finish, margin=DEADLINE - finish,
                arguments=args, results=memory["results"], common=common)


def main():
    raw = (ROOT / "conditioned-image.json").read_bytes()
    assert sha256(raw).hexdigest() == DIGEST
    parent = json.loads(raw)
    assert RING <= 512 and FIXED == 129 and LEAD == 2250
    hits = ring_hits()
    windows = (LEAD, LEAD + WORDS - 1, LEAD + WORDS)
    opportunities = [sum(hits[:t]) for t in windows]
    assert opportunities == [1488, 3276, 3276]
    tested = (
        Schedule("original", retain=False),
        Schedule("one_bank"),
        Schedule("tie", small=213),
        Schedule("first_win", small=214),
        Schedule("no_delay", small=408),
        Schedule("direct_forward", bypass=True),
        Schedule("independent_halves", halves=True),
    )
    cases = [replay(s, hits, parent["memory"]) for s in tested]
    assert cases[0]["ticks"] == parent["delivery"]["ticks"]
    assert [c["margin"] for c in cases] == [-1914, -426, 0, 2, 390, 390, 342]
    result = dict(parent_sha256=DIGEST, control=controls(), reserved_ticks=FIXED,
                  initial_read=LEAD, ring_words=RING, raw_hits=sum(hits),
                  prefixes=windows, free_ticks=opportunities, results=cases)
    Path("weight-arrivals.json").write_text(json.dumps(result, indent=2) + "\n")
    print([(c["case"], c["ticks"]) for c in cases])


if __name__ == "__main__":
    main()
