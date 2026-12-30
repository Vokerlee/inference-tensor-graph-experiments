"""One resident panel plus one spare record per single-access bank."""

from dataclasses import dataclass, field

PANELS = 26
BLOCKS = 128
PERIOD = PANELS * BLOCKS
SPARE = PERIOD // 2


def tile_order(index):
    return divmod(index, PANELS)


def matrix_order(index, swap=True):
    panel, tile = divmod(index, BLOCKS)
    if swap:
        tile ^= (panel ^ (index // PANELS)) & 1
    return tile, panel


def bank(group, tile, panel):
    return (group ^ tile ^ panel) & 1


def order_control():
    assert sorted(map(matrix_order, range(PERIOD))) == list(map(tile_order, range(PERIOD)))
    collisions = 0
    for i in range(PERIOD):
        target = bank(1, *tile_order(i))
        assert target != bank(0, *matrix_order(i))
        collisions += int(target == bank(0, *matrix_order(i, False)))
    assert collisions
    return collisions


@dataclass
class Store:
    """The tags below identify data for validation. Hardware stores just payloads."""

    slots: list = field(default_factory=lambda: [[None] * (SPARE + 1) for _ in range(2)])
    maps: list = field(default_factory=lambda: [[None] * PERIOD for _ in range(2)])
    free: list = field(default_factory=lambda: [SPARE, SPARE])
    reads: int = 0
    writes: int = 0

    def write(self, epoch, item, address):
        b = bank(epoch, *item)
        assert self.slots[b][address] is None
        self.slots[b][address] = (epoch, item)
        self.maps[epoch % 2][item[0] * PANELS + item[1]] = address
        self.writes += 1
        return b

    def read(self, epoch, item):
        b = bank(epoch, *item)
        address = self.maps[epoch % 2][item[0] * PANELS + item[1]]
        assert self.slots[b][address] == (epoch, item)
        self.slots[b][address] = None
        self.reads += 1
        return b, address


def check_buffer(groups, write_order, read_order):
    memory = Store()
    for i in range(PERIOD):
        memory.write(0, write_order(i), i // 2)
    for group in range(1, groups):
        for start in range(0, PERIOD, 2):
            released = [None, None]
            for i in (start, start + 1):
                old = read_order(i)
                new = write_order(i)
                destination = bank(group, *new)
                source, address = memory.read(group - 1, old)
                assert source != destination and released[source] is None
                released[source] = address
                memory.write(group, new, memory.free[destination])
            assert None not in released
            memory.free = released
    for i in range(PERIOD):
        memory.read(groups - 1, read_order(i))
    assert memory.writes == memory.reads == groups * PERIOD
    assert all(value is None for side in memory.slots for value in side)
    return dict(records=memory.reads, slots_per_bank=SPARE + 1)
