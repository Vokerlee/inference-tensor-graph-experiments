"""Check the service calendar of a delayed bias between two pointwise products."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path


@dataclass(frozen=True)
class Shape:
    rows: int = 2048
    matrix_delay: int = 128
    vector_delay: int = 1
    vector_interval: int = 1

    def __post_init__(self):
        if min(asdict(self).values()) <= 0:
            raise ValueError("positive dimensions and delays required")


@dataclass(frozen=True)
class Calendar:
    early: int
    # Times for bias products, first products, vector work and dependent products.
    offsets: tuple[int, int]
    first: tuple[range, range]
    activation: tuple[range, range]
    second: range


def calendar(shape, early):
    """Use each first-layer weight panel once, then switch to the next layer."""
    n = shape.rows
    if not 0 <= early <= n:
        raise ValueError("early work is restricted to the first panel")
    bias = (0, 1 + n - early)
    first = (range(1, bias[1]), range(bias[1] + 1, bias[1] + 1 + n))
    start = shape.matrix_delay + max(0, 2 - early)
    gap = shape.vector_interval
    vector = tuple(range(start + p * n * gap, start + (p + 1) * n * gap, gap)
                   for p in (0, 1))
    # Start late enough that even the last pair can be read on its issue tick.
    next_start = max(first[1].stop, vector[1][-1] + shape.vector_delay - n + 1)
    return Calendar(early, bias, first, vector, range(next_start, next_start + n))


def verify(shape, plan):
    """Reconstruct dependencies and occupancies from the individual issues."""
    n = shape.rows
    available = {(0, i): 0 for i in range(plan.early)}
    events = {}
    fifo = {}

    def put(clock, event):
        assert clock >= 0 and clock not in events, (clock, event, events.get(clock))
        events[clock] = event

    for p in (0, 1):
        put(plan.offsets[p], ("bias", p))
        offset = plan.early if p == 0 else 0
        for i, clock in enumerate(plan.first[p], offset):
            put(clock, ("first", p, i))
            assert (p, i) not in available
            available[p, i] = clock + shape.matrix_delay
    assert len(available) == 2 * n
    last_vector = -shape.vector_interval
    ready = {}
    for p in (0, 1):
        assert len(plan.activation[p]) == n
        for i, clock in enumerate(plan.activation[p]):
            assert clock >= last_vector + shape.vector_interval
            assert clock >= plan.offsets[p] + shape.matrix_delay
            start = available[p, i]
            assert start <= clock
            # Half-open lifetime. Same-tick forwarding and read-before-write.
            fifo[start] = fifo.get(start, 0) + 1
            fifo[clock] = fifo.get(clock, 0) - 1
            ready[p, i] = clock + shape.vector_delay
            last_vector = clock
    assert len(plan.second) == n
    for i, clock in enumerate(plan.second):
        put(clock, ("second", i))
        assert clock >= max(ready[0, i], ready[1, i])

    used = peak = 0
    for tick in sorted(fifo):
        used += fifo[tick]
        assert used >= 0
        peak = max(peak, used)
    assert used == 0 and peak <= 2 * n
    if shape.vector_interval == 1:
        assert peak <= max(1, plan.early)
    assert len(events) == 3 * n + 2 - plan.early

    # No hidden weight switches between fragments of the same panel.
    panels = [event[1] if event[0] != "second" else 2
              for _, event in sorted(events.items())]
    assert panels == sorted(panels)
    stop = max(events) + 1
    elementary = max(3 * n - plan.early, (2 * n - 1) * shape.vector_interval
                     + shape.vector_delay + 1)
    assert stop >= elementary
    return {
        "early_results": plan.early,
        "queue_peak_records": peak,
        "queue_bytes": peak * 128 * 4,
        "grant_free_corrections_lower": elementary,
        "first_vector": plan.activation[0].start,
        "last_vector": last_vector,
        "first_dependent_product": plan.second.start,
        "matrix_issues_after_reply": len(events),
        "issue_horizon": stop,
        "completion_horizon": stop + shape.matrix_delay,
        "issue_digest": sha256(json.dumps(sorted(events.items())).encode()).hexdigest(),
    }


def decision(shape):
    n = shape.rows
    tail = (2 * n - 1) * shape.vector_interval + shape.vector_delay + 1
    knee = min(n, max(2, 3 * n + 2 - shape.matrix_delay - tail))
    rows = sorted({0, 1, n // 2, max(0, knee - 1), knee, n})
    programs = [verify(shape, calendar(shape, k)) for k in rows]
    separate = min(max(3 * n - k, (2 * n - 1) * shape.vector_interval
                       + k + shape.vector_delay + 1) for k in range(n + 1))
    return {
        "shape": asdict(shape),
        "calendars": programs,
        "two_bias_program_best": min(x["issue_horizon"] for x in programs),
        "wait_lower": max(3 * n, tail),
        "one_extra_vector_tick_per_saved_packet_lower": separate,
        "activation_banks_bytes": 2 * n * 128,
        "raw_inputs_bytes": n * 64,
        "resident_weights_bytes": 2 * 64 * 256,
        "bias_registers_bytes": 2 * 128 * 4,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {f"interval_{interval}": decision(Shape(vector_interval=interval))
              for interval in (1, 2)}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
