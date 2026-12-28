"""Sharp first-read threshold over every known two-layout cost table."""

from itertools import product

from layout_advice import Advice
from layout_joint_brute import legal_codes
from layout_joint_stream import JointStream, widths


def first_read(blocks, bits, extra):
    """Minimum first packet for the clipped stream; allow price-specific codes."""
    if blocks < 1 or bits < 1 or extra < 0:
        raise ValueError("invalid request format")
    for prepaid in range((blocks-1)*bits+1):
        rounding = blocks-1-prepaid//bits
        if ((1 << extra)-1) << prepaid >= rounding:
            return bits+extra+prepaid
    raise AssertionError("all bits up front always suffice")


def extremal(blocks, bits):
    """After the initial choice, zero preserves the layout. Other symbols reset it."""
    def price(i, p, m, f):
        if i == 0:
            return 0
        return int(p != f if m == 0 else p != 0)

    layers = [[[[(price(i, p, m, f), f, 2*p+f) for f in (0, 1)]
                for m in range(1 << bits)] for p in (0, 1)] for i in range(blocks)]
    return layers, (1, 0), 0


def bound(packets, bits):
    """Maximum number of distinguishable states per decoded first request."""
    demand = 1
    for b in reversed(packets[1:]):
        demand = (demand << (bits-b)) + int(b != 0)
    return demand


def audit():
    # Test every binary three-block calendar with subsequent packets
    # at or below the raw rate. Independent enumeration sees only the
    # physical prices and the packet lengths.
    small = extremal(3, 1)
    for packets in product(range(1, 5), range(2), range(2)):
        ready = (1 << (packets[0]-1)) >= bound(packets, 1)
        assert legal_codes(small, packets) == ready

    tests = 0
    for n, w in product((*range(1, 14), 16, 32, 64, 128), (1, 2, 3, 4)):
        base = Advice(extremal(n, w))
        for extra in range(6):
            minimum = first_read(n, w, extra)
            for initial in (minimum-1, minimum):
                if initial < w+extra:
                    # Even a full-rate packet at every later block would
                    # leave a bit of this specified payload undelivered.
                    continue
                schedule = widths(n, w, initial-w, extra)
                assert schedule[0] == initial
                prepaid = initial-w-extra
                limit = (1 << prepaid) + n-1-prepaid//w
                assert limit == bound(schedule, w)
                stream = JointStream(base, schedule)
                assert all(d.total == limit for d in stream.need[1].values())
                assert (stream.count == 1) == (initial >= minimum)
                tests += 1
    for n, w in ((12, 3), (16, 2), (64, 3), (128, 3)):
        values = [first_read(n, w, extra) for extra in range(5)]
        print(f"{n} blocks at {w} bits: {values}")
    print(f"{tests} budget boundaries and 16 exhaustive decoding trees verified")


if __name__ == "__main__":
    audit()
