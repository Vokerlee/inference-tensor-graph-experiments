"""Panel-level traffic and schedule for a native W8, signed-code matrix unit."""

from dataclasses import dataclass

K = 256
N = 128
LOCAL = 2 ** 21
GLOBAL = 2 ** 26


def divide(x, y):
    return (x + y - 1) // y


def ordinary(op):
    return op.rows * divide(op.inner, K) * divide(op.outputs, N) * op.copies


def spatial_costs(op):
    """Direct lowering, optimistic wide F(2,3) and byte digit F(2,3)."""
    native = ordinary(op)
    if op.family != "spatial":
        return native, native, native
    assert op.rows % 4 == 0 and op.inner % 9 == 0
    cost = op.rows // 4 * divide(op.inner // 9, K) * divide(op.outputs, N)
    # B has two nonzero entries per row per axis. Unscaled G has
    # one entry at endpoints and three at the two interior points.
    return native, 16 * cost, 2 * (4 + 2 * 12) * cost


@dataclass(frozen=True)
class Group:
    size: int
    chunk: int
    prefix: int

    @classmethod
    def for_inner(cls, inner):
        chunk = inner % K
        if inner < K or not chunk or K % chunk:
            return None
        return cls(K // chunk, chunk, inner // K - 1)

    @property
    def inner(self):
        return self.prefix * K + K + self.chunk

    @property
    def group_bytes(self):
        return self.size * self.inner

    def phases(self, rows):
        assert rows % self.size == 0
        # First the anchor and each private packet, then ordinary prefix panels.
        return [rows // self.size] * (self.size + 1) + [rows] * self.prefix

    def tile(self, op):
        # Ping-pong staging and two local RHS tile slots are charged together.
        reserve = 2 * self.group_bytes + 2 * K * N
        limit = min((LOCAL - reserve) // self.inner, LOCAL // (N * 4))
        rows = min(limit, op.rows)
        return rows // self.size * self.size

    def tiles(self, op):
        size = self.tile(op)
        assert size and op.rows % self.size == 0
        for start in range(0, op.rows, size):
            yield min(size, op.rows - start)

    def cost(self, op):
        panels = divide(op.outputs, N)
        totals = dict(prepare=0, compute=0, fills=0, hidden=0, split_spill=0,
                      output_rows=0, accumulator_reads=0, packed_bytes=0,
                      rhs_bytes=0, local_peak=0, result_peak=0, global_peak=0)
        for rows in self.tiles(op):
            phases = self.phases(rows)
            count = len(phases) * panels
            work = sum(phases) * panels
            assert work * K == rows * self.inner * panels
            totals["compute"] += work
            # Single 128-element stage, plus drain of one full staging group.
            totals["prepare"] += (rows + self.size) * self.inner // 128
            totals["fills"] += count * N
            totals["rhs_bytes"] += count * N * K
            totals["packed_bytes"] += rows * self.inner
            # Alternative: local load of the next RHS overlaps matrix execution.
            totals["hidden"] += sum(max(n, N) for n in phases) * panels + min(N, phases[-1])
            totals["output_rows"] += work
            totals["accumulator_reads"] += (self.prefix + 1) * rows * panels
            # For the native split each row spans two tail fragments.
            totals["split_spill"] += (self.prefix + 2) * rows * panels
            inputs = rows * self.inner + 2 * self.group_bytes + 2 * K * N
            results = rows * N * 4
            # Active local tile, compact source, offline expanded RHS, output of one layer.
            backing = op.rows * self.inner + count * N * K + op.outputs * op.rows * 4
            assert inputs <= LOCAL and results <= LOCAL and backing <= GLOBAL
            for key, value in (("local_peak", inputs), ("result_peak", results),
                               ("global_peak", backing)):
                totals[key] = max(totals[key], value)
        totals["serial"] = totals["prepare"] + totals["compute"] + totals["fills"]
        totals["overlap"] = totals["prepare"] + totals["hidden"]
        return totals


def transpose(op):
    return op.outputs * divide(op.inner, K) * divide(op.rows, N) * op.copies


def gate_margin(op, schedule):
    # Optimistic direct competitor: free transpose, best possible fills.
    bound = min(ordinary(op), transpose(op))
    panels = divide(op.outputs, N)
    drain = divide(op.rows * op.outputs * 4, K)
    return {
        "free_orientation": bound,
        "max_prep_to_tie": bound - schedule["compute"] - schedule["fills"],
        "extra_return_slots_to_tie": bound - schedule["serial"],
        "drain": drain,
        "panel_count": panels,
        "padded_with_drain": bound + drain,
        "serial_with_drain": schedule["serial"] + drain,
    }
