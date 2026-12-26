"""Check a two-panel bias calendar and a lower bound allowing arbitrary replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


N = 2048
CLASSES = 64
LATENCY = 128
GROUP = N // CLASSES


def relaxed_control(stall, resident=1):
    """Minimize over distinct free-add vectors and arbitrary individual fixes."""
    best = None
    for m in range(2 * CLASSES + 1):
        # Grant an entire class per vector. Even distinct fixes beyond the
        # prepared records are allowed if they consume an exclusive vector tick.
        base_matrix = 3 * N - m * GROUP
        base_vector = 2 * N + 1 + max(0, m - resident) * stall
        crossing = max(0, (base_matrix - base_vector) // 2)
        for fixes in {0, crossing, crossing + 1}:
            horizon = max(N, base_matrix - fixes, base_vector + fixes)
            best = min((horizon, m, fixes), best or (horizon, m, fixes))
    return dict(zip(("lower", "bias_count", "separate_fixes"), best, strict=True))


def schedule(stall):
    """All early first-panel products are resident. Classes are consecutive."""
    issues = {}
    ready = {}
    matrix_ready = {}
    queue = {}
    digest = sha256()

    def issue(tick, key):
        assert tick not in issues
        issues[tick] = key
        return tick + LATENCY

    for panel in (0, 1):
        for label in range(CLASSES):
            ready[panel, label] = issue(panel * CLASSES + label, ("bias", panel, label))
    for i in range(N):
        matrix_ready[0, i] = 0
        matrix_ready[1, i] = issue(2 * CLASSES + i, ("raw", i))

    activated = {}
    last = -1
    for panel in (0, 1):
        for i in range(N):
            label = i // GROUP
            group_index = panel * CLASSES + label
            tick = LATENCY + panel * N + i + stall * group_index
            start = matrix_ready[panel, i]
            assert tick >= ready[panel, label] and tick >= start
            assert tick > last
            if i % GROUP == 0 and group_index:
                assert tick - last - 1 >= stall
            queue[start] = queue.get(start, 0) + 1
            queue[tick] = queue.get(tick, 0) - 1
            activated[panel, i] = tick + 1
            digest.update(f"{panel} {i} {label} {start} {tick}\n".encode())
            last = tick

    # A reply bias is produced at most once per cycle. It may be forwarded
    # on the matching cycle. The table supports an independent read port.
    assert len(set(ready.values())) == 2 * CLASSES
    occupancy = peak = 0
    for tick in sorted(queue):
        occupancy += queue[tick]
        assert occupancy >= 0
        peak = max(peak, occupancy)
    assert occupancy == 0
    next_issue = 2 * CLASSES + N
    for i in range(N):
        tick = max(next_issue, activated[0, i], activated[1, i])
        issue(tick, ("second", i))
        digest.update(f"second {i} {tick}\n".encode())
        next_issue = tick + 1
    assert len(issues) == 2 * CLASSES + 2 * N
    return {
        "exclusive_retarget_ticks": stall,
        "matrix_issues": len(issues),
        "queue_packets": peak,
        "retained_bytes": peak * 512,
        "table_bytes": 2 * CLASSES * 512,
        "selector_bits_if_not_grouped": N * (CLASSES - 1).bit_length(),
        "issue_horizon": next_issue,
        "end_with_drain": next_issue + LATENCY,
        "schedule_sha256": digest.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "position_count": N,
        "classes": CLASSES,
        "latency": LATENCY,
        "grouped": [schedule(stall) for stall in (0, 1, 2, 3, 8)],
        "compiler_lower": {str(stall): relaxed_control(stall) for stall in (0, 1, 2, 3, 8)},
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
