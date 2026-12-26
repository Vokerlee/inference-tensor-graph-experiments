"""Issue calendars for the frozen projection and separate context assumptions."""

from collections import Counter
import json
from pathlib import Path


PREFIX, PANELS, CHANNELS = 48, 10, 320
K, OUTPUT, SLAB, MODES = 256, 128, 64, 4
PACKETS = PREFIX * PANELS
TAIL = 2 * PANELS
DENSE = 2 * PACKETS + TAIL


def feed_calendar(exponents):
    """The producer releases row i at 12*i. Count only issue slots."""
    predictions = Counter()
    final = exponents[-1]
    shifts = [final - exponent for exponent in exponents[:-1]]
    assert len(shifts) == PREFIX and all(0 <= t < MODES for t in shifts)
    for i, t in enumerate(shifts):
        # Ten partials and two attempts at already finishing a packet.
        guesses = [(2 * i + j) % MODES for j in range(2)]
        predictions["balanced"] += t in guesses
        predictions["current_after_split"] += 2 * (t == 0)
        # Twelve ticks also allow six full direct predictions.
        predictions["current_direct"] += 6 * (t == 0)

    available = 12 * PREFIX
    spare = available - PACKETS
    late = {
        "wait": DENSE,
        "preview": DENSE - available,
        "current_direct": DENSE - 2 * predictions["current_direct"],
        "split": DENSE - PACKETS,
        "split_balanced": DENSE - PACKETS - predictions["balanced"],
        "split_current": DENSE - PACKETS - predictions["current_after_split"],
        "one_prefix_step_worst_balanced": DENSE - PACKETS - spare // MODES,
    }
    assert late["current_direct"] >= late["preview"]
    assert late["split_current"] >= late["preview"]
    return dict(pre_reply_slots=available, late_issues=late,
                all_four_direct_early=2 * PACKETS * MODES,
                all_four_reuse_early=PACKETS * (1 + MODES),
                split_with_spare_max_pending_bytes=(PACKETS + spare) * OUTPUT * 4)


def serial_calendar():
    # The last inverted bottleneck projection has 960 inputs and 320 outputs.
    producer = (PREFIX + 1) * 4 * 3
    return dict(producer=producer, no_drain_wait=producer + DENSE,
                no_drain_split=producer + PACKETS + DENSE - PACKETS,
                drain_assumption=128, with_drain_wait=producer + 128 + DENSE,
                with_drain_128_prepared=producer + 128 + DENSE - 128)


def patch(early, destinations, pending):
    """One block, one common step, one refill, measured in issue ticks."""
    per_row = (MODES + destinations - 1) // destinations
    e = min(early, pending, PREFIX * per_row)
    hits = [0] * MODES
    # Each row gets consecutive sheets. A sheet serves one mode per slot.
    # Use mode groups [s, s + destinations, ...] for destination s.
    for index in range(e):
        hits_in_sheet = index % per_row
        for slot in range(destinations):
            modes = list(range(slot, MODES, destinations))
            if hits_in_sheet < len(modes):
                hits[modes[hits_in_sheet]] += 1
    assert min(hits) == e // per_row
    load_ticks = SLAB * OUTPUT // 256
    # One row not available for speculation needs both issues.
    return dict(hits=hits, worst=2 + 2 * PREFIX - min(hits) + load_ticks,
                observed=2 + 2 * PREFIX - hits[0] + load_ticks)


def ordinary_prefix():
    """Three outcomes overwrite slab zero, one overwrites slab one."""
    guesses = [i % 3 for i in range(PREFIX)]
    hits = [guesses.count(t) for t in range(3)] + [PREFIX]
    # The fourth outcome pays for two slabs under prefix-only loading.
    durations = [2 + 2 * PREFIX - hit + 32 * (1 + (t == 3)) for t, hit in enumerate(hits)]
    assert max(durations) == 2 + PREFIX + 64
    return dict(hits=hits, duration=durations)


def main():
    report = json.loads(Path("mobile.json").read_text())
    assert report["panel_missing_rows"] == [0] * PANELS
    exponents = report["projection"]["prefix_exponents"]
    assert exponents[-2] == exponents[-1]
    calendar = {
        "independent": feed_calendar(exponents),
        "serial": serial_calendar(),
        "resident_bytes": {
            "compact_rhs": PANELS * CHANNELS * OUTPUT,
            "all_five_panels": PANELS * 5 * K * OUTPUT,
            "padded_wait_rhs": PANELS * 2 * K * OUTPUT,
            "profiles_per_256B_row": (PREFIX + 1) * 256,
            "one_pending": PACKETS * OUTPUT * 4,
            "all_four_answers": MODES * PACKETS * OUTPUT * 4,
        },
        "one_panel": {
            "prefix_48": ordinary_prefix(),
            "wait_with_first_tile_loaded": 2 * (PREFIX + 1) + 32,
            **{f"early_{e}_slots_{p}": patch(e, p, PREFIX)
               for e in (12, 48) for p in (1, 2, 4)},
            "all_prepared_fixed_slot": patch(192, 1, 192),
        },
    }
    Path("issue.json").write_text(json.dumps(calendar, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
