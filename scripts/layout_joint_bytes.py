"""Five byte-sized packets for twelve three-bit requests.

The first four bytes arrive at blocks 1, 3, 5 and 7. Compare delivery
of the final byte before 10, 11 or 12. Every request must be decoded at
its own block. The price table is known at both ends.
"""

from itertools import product
import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_joint_bound import extremal
from layout_joint_brute import legal_codes
from layout_joint_check import audit
from layout_joint_stream import JointStream
from layout_joint_table import record
from layout_lookahead import transitions


def universal(packets, symbols):
    """Tight maximum first-packet demand for any subsequent capacities."""
    if symbols < 2 or not packets or min(packets) < 0:
        raise ValueError("invalid alphabet or packet calendar")
    levels = [1]
    for width in reversed(packets[1:]):
        levels.append(2+((symbols*levels[-1]-2) >> width))
    return list(reversed(levels))


def calendar(last):
    return [8 if i in (1, 3, 5, 7, last) else 0 for i in range(1, 13)]


def parity_chain():
    """Each outgoing boundary must predict the parity of the following group."""
    boundaries = (2, 4, 6, 10, 12)

    def cost(i, p, m, f):
        if i <= 2:
            return 0
        remaining = p ^ (m.bit_count() & 1)
        return remaining if i in boundaries else int(f != remaining)

    return ([[[[(cost(i, p, m, f), f, 2*p+f) for f in (0, 1)]
               for m in range(8)] for p in (0, 1)] for i in range(1, 13)], (0, 0), 0)


def systematic_obstruction():
    """Lower bound even if every early hint is made available at the start."""
    cuts = (2, 4, 6, 10)
    # Of the next group's flags, at most 8*k-3*i can have arrived raw.
    missing = [3*(j-i)-(8*k-3*i) for k, (i, j) in
               enumerate(zip(cuts, (4, 6, 10, 12), strict=True), 1)]
    assert min(missing) > 0
    spare = 32-3*cuts[-1]
    assert len(cuts) > spare

    # For any fixed placement, vary one unavailable flag of each group.
    # Positions within the group are immaterial for parity. Check every
    # position and both values via the zero-cost transition relation.
    layers, _, _ = parity_chain()
    for cut, stop in zip(cuts, (4, 6, 10, 12), strict=True):
        for pos, bit, value in product(range(cut, stop), range(3), range(2)):
            for incoming in (0, 1):
                states = {incoming}
                for at in range(cut, stop):
                    m = value << bit if at == pos else 0
                    states = {f for p in states for cost, f, _ in layers[at][p][m] if cost == 0}
                assert states == ({0, 1} if incoming == value else set())
    return dict(missing=missing, hints_by_cut_10=spare, necessary=len(cuts))


def check():
    # Exhaustive decoding trees with nonuniform rates, including bytes
    # wider than the input alphabet on intermediate steps.
    game = extremal(3, 1)
    small = 0
    for packets in product(range(4), repeat=3):
        levels = universal(packets, 2)
        assert legal_codes(game, packets) == (2*levels[0] <= (1 << packets[0]))
        small += 1

    results = {}
    for last in (10, 11, 12):
        packets = calendar(last)
        levels = universal(packets, 8)
        code = JointStream(Advice(extremal(12, 3)), packets)
        assert code.count == (8*levels[0]+255)//256
        assert (code.count == 1) == (last <= 11)
        results[str(last)] = dict(demand=levels, first_symbols=8*levels[0])
    calendar11 = calendar(11)
    parity = parity_chain()
    policy = JointStream(Advice(parity), calendar11)
    assert audit(parity, policy)["words"] == 2**36
    profiles = {}
    for name in ("axis-2-0", "axis-2-1"):
        data = json.loads((REPLAY/(name+".json")).read_bytes())
        tables = transitions("axis", data["rows"], data["final_ns"])
        policy = JointStream(Advice(tables[:3]), calendar11)
        assert audit(tables[:3], policy)["words"] == 2**36
        profiles[name] = record(tables, name, calendar11)
        profiles[name]["last_at_12"] = JointStream(Advice(tables[:3]), calendar(12)).count == 1
    return dict(small=small, universal=results, obstruction=systematic_obstruction(),
                profiles=profiles)


if __name__ == "__main__":
    report = check()
    print(json.dumps(report, indent=2))
    if len(sys.argv) > 1:
        assert json.loads(Path(sys.argv[1]).read_bytes()) == report
    else:
        Path("bytes.json").write_text(json.dumps(report, indent=2)+"\n")
