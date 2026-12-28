"""Can a single worker own each order throughout the minimax schedule?"""

from fractions import Fraction
import json
from pathlib import Path

from pbqp_pinned import schedule
from pbqp_tape_check import load


def finish(work, volume, lanes):
    """Stop when any scheduled prefix proves the target graph optimal."""
    first = volume
    for lane in lanes:
        remaining = list(work)
        used = 0
        for order, length in lane:
            if remaining[order] <= length:
                first = min(first, used + remaining[order])
                break
            used += length
            remaining[order] -= length
    return first


def audit(rows, lanes, limit):
    owners = {}
    for i, lane in enumerate(lanes):
        for j, count in lane:
            assert 0 <= j < 32 and count > 0
            assert owners.setdefault(j, i) == i
    costs = [Fraction(finish(w, v, lanes), min(w)) for w, v in rows.values()]
    assert max(costs) <= limit
    print("worst", max(costs), "orders", len(owners),
          "runs", sum(map(len, lanes)), flush=True)
    return str(max(costs))


def main():
    rows = load()
    assert len(rows) == 4224
    root = Path("reports/statistics/2026-12-28-pbqp-geometry/races")
    limits = json.loads((root / "schedules/ratios.json").read_bytes())
    proofs = {}
    for p in (4, 5, 6):
        result = proofs[p] = {}
        for price in (Fraction(limits[str(p)]["pausable"]), Fraction({4: 12, 5: 10, 6: 10}[p], 5)):
            trial = schedule(rows, p-1, numerator=price.numerator,
                             denominator=price.denominator, first_only=True)
            result[str(price)] = trial
            print(p, str(price), trial["status"], flush=True)
            if "lanes" in trial:
                trial["attained"] = audit(rows, trial["lanes"], price)
                break
    Path("owners.json").write_text(json.dumps(proofs, indent=2)+"\n")


if __name__ == "__main__":
    main()
