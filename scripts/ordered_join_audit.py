"""Audit native result reads without using the compiler's component formula."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from random import Random
import json

from ordered_join import Plan, compile_plan


@cache
def mask_optimum(replies: int, budget: int, fraction: Fraction) -> int | None:
    """Search arbitrary overlap, even reads of non-neighbors or many registers.

    For each subset S, at most floor(|S| / fraction) replies can use
    only registers in S. Identical read-mask multisets are visited once.
    No partition, tree, order or linear coefficient restriction is used.
    """
    full = (1 << budget) - 1
    masks = sorted(range(1, full + 1), key=int.bit_count)
    containers = {
        m: [s for s in masks if m & s == m]
        for m in masks
    }
    capacity = [int(s.bit_count() / fraction) for s in range(full + 1)]
    if capacity[full] < replies:
        return None

    def feasible(start: int, left: int, cost: int) -> bool:
        if left == 0:
            return True
        for index in range(start, len(masks)):
            m = masks[index]
            if m.bit_count() * left > cost:
                break
            if any(capacity[s] == 0 for s in containers[m]):
                continue
            for s in containers[m]:
                capacity[s] -= 1
            if feasible(index, left - 1, cost - m.bit_count()):
                return True
            for s in containers[m]:
                capacity[s] += 1
        return False

    for cost in range(replies, replies * budget + 1):
        if feasible(0, replies, cost):
            return cost
    raise AssertionError("all-register masks should have been feasible")


def audit_digits(plan: Plan, demand: int, limit: int) -> int:
    """Every signed monotone profile is in a signed prefix simplex."""
    replies = len(plan.reads)
    profiles = [
        (value,) * end + (0,) * (replies - end)
        for value in (limit, -limit)
        for end in range(1, replies + 1)
    ] + [(0,) * replies]
    for reply, edge in enumerate(plan.reads):
        assert len(edge) == 1 or len(edge) == 2 and edge[1] == edge[0] + 1
        assert sum(reply in tree for tree in plan.trees) >= demand
    for channel, tree in enumerate(plan.trees):
        assert len(tree) == plan.issue_count
        for digits in profiles:
            early = plan.operands(channel, digits)
            assert all(type(v) is int and abs(v) <= limit for v in early)
            for reply, edge in enumerate(plan.reads):
                residual = digits[reply] - sum(early[i] for i in edge)
                assert abs(residual) <= limit
                if reply in tree:
                    assert residual == 0
    return len(profiles) * len(plan.trees)


def audit_masks() -> dict:
    checked = rejected = vertices = 0
    for replies in range(1, 7):
        for budget in range(1, replies + 1):
            for channels in range(1, 9):
                for demand in range(1, channels + 1):
                    optimum = mask_optimum(replies, budget, Fraction(demand, channels))
                    checked += 1
                    try:
                        plan = compile_plan(replies, channels, demand, budget)
                    except ValueError as error:
                        assert str(error) == "insufficient issue budget" and optimum is None
                        rejected += 1
                        continue
                    assert plan.issue_count <= budget
                    assert sum(map(len, plan.reads)) == optimum
                    vertices += audit_digits(plan, demand, 7)
    return dict(cases=checked, infeasible=rejected, channel_vertices=vertices)


@dataclass(frozen=True)
class Panel:
    ready: int
    late: int
    steps: tuple[int, ...]
    limit: int
    issues: int
    reads: int
    singles_only: int


def convert(value: int, step: int, limit: int) -> int:
    quotient, rest = divmod(abs(value), step)
    if 2 * rest > step or (2 * rest == step and quotient % 2):
        quotient += 1
    return min(limit, quotient) * (-1 if value < 0 else 1)


def matmul(digits: list[int], weights: list[list[int]]) -> list[int]:
    assert len(weights) == len(digits)
    return [sum(x * w for x, w in zip(digits, column)) for column in zip(*weights)]


def audit_panel(case: Panel) -> dict:
    lanes, outputs, rows = 256, 128, 17
    width = case.ready + case.late
    count = len(case.steps)
    demand = width - lanes
    plan = compile_plan(count, case.ready, demand, case.issues)
    assert plan.issue_count == case.issues
    assert sum(map(len, plan.reads)) == case.reads
    vertices = audit_digits(plan, demand, case.limit)
    for budget in (case.singles_only - 1, case.singles_only):
        other = compile_plan(count, case.ready, demand, budget)
        assert (max(map(len, other.reads)) == 1) == (budget == case.singles_only)

    # The first distinguishing scalar for each step produces a triangular witness.
    for index, step in enumerate(case.steps):
        value = step // 2 + 1
        assert value <= 16 * case.limit
        assert round(Fraction(value, step)) == 1
        assert all(round(Fraction(value, s)) == 0 for s in case.steps[index + 1:])

    rng = Random(20261227 + case.ready)
    weights = [[rng.randrange(-127, 128) for _ in range(outputs)] for _ in range(width)]
    assert all(any(vector) for vector in weights)
    mismatches = corrupted = 0
    peak = 0
    late_counts = []
    for row in range(rows):
        bound = 16 * case.limit
        raw = [rng.randint(-bound, bound) for _ in weights]
        if row == 0:
            raw = [(-1) ** i * bound for i in range(width)]
        elif row == 1:
            raw = [case.steps[i % count] // 2 * (-1) ** i for i in range(width)]
        local = [
            tuple(convert(x, step, case.limit) for step in case.steps)
            for x in raw[:case.ready]
        ]
        prepared = [plan.operands(j, digits) for j, digits in enumerate(local)]
        registers = [
            matmul(list(operand), weights[:case.ready])
            for operand in zip(*prepared)
        ]
        assert len(registers) == case.issues

        for t, step in enumerate(case.steps):
            reads = plan.reads[t]
            selected = [sum(registers[i][o] for i in reads) for o in range(outputs)]
            indices, digits = [], []
            for j, tree in enumerate(plan.trees):
                if t not in tree:
                    indices.append(j)
                    digits.append(local[j][t] - sum(prepared[j][i] for i in reads))
            for j in range(case.ready, width):
                indices.append(j)
                digits.append(convert(raw[j], step, case.limit))
            assert 0 < len(digits) <= lanes
            late_counts.append(len(digits))
            assert all(abs(x) <= case.limit for x in digits)
            repair = matmul(digits, [weights[j] for j in indices])

            # Independent rounding and direct column accumulation on all inputs.
            plain = [round(Fraction(value, step)) for value in raw]
            assert all(abs(v) <= case.limit for v in plain)
            for o, part in enumerate(selected):
                actual = part + repair[o]
                expected = sum(weights[j][o] * x for j, x in enumerate(plain))
                mismatches += actual != expected
                peak = max(peak, abs(actual), abs(part), abs(repair[o]))
                if len(reads) == 2:
                    corrupted += (actual - registers[reads[-1]][o]) != expected

    assert mismatches == 0 and corrupted > 0
    return dict(
        ready=case.ready, late=case.late, steps=case.steps, rows=rows,
        issues=plan.issue_count, reads=plan.reads, channel_vertices=vertices,
        late_lanes=[min(late_counts), max(late_counts)], entries=rows * count * outputs,
        mismatches=mismatches, changed_if_second_read_dropped=corrupted,
        observed_peak_partial_repair_or_final=peak,
    )


def main() -> None:
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    cases = (
        Panel(96, 224, tuple(16 << t for t in range(4)), 7, 3, 5, 4),
        Panel(224, 160, tuple((16 + t) << t for t in range(8)), 127, 5, 11, 8),
    )
    digits = [7] * 4
    dense_residual = digits[-1] - sum(digits[:3])
    assert dense_residual == -14
    result = dict(
        masks=audit_masks(),
        panels=[audit_panel(case) for case in cases],
        dense_residual=dense_residual,
    )
    Path("ordered-join.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
