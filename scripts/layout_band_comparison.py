"""Bound the price effect of adding BF16 to a fixed INT8 policy."""
from bisect import bisect_left
from itertools import product


def price_range(profile, tables, cells, *, feedback=False):
    """Extrema of Graded minus Partial on a shared or branching band stream.

    Each entry of cells specifies the possible Partial bands before one
    block. With feedback, Graded can see different bands only after an
    earlier kernel differs. This is an upper envelope over band sequences,
    not a claim that the network can produce all sequences.
    """
    base, rich = tables["partial"], tables["graded"]
    start = profile["start"]
    active = {(0, start, 0, start, False): (0, 0)}
    for prices, allowed in zip(profile["costs"], cells, strict=True):
        following = {}
        for (u, p, v, q, split), (lo, hi) in active.items():
            for a in allowed:
                old, s = base[u][1][a]
                alternatives = range(4) if split else (a,)
                for b in alternatives:
                    new, t = rich[v][1][b]
                    delta = prices[new][q] - prices[old][p]
                    key = (s, profile["options"][old][1], t, profile["options"][new][1],
                           split or (feedback and old != new))
                    low, high = following.get(key, (lo + delta, hi + delta))
                    following[key] = min(low, lo + delta), max(high, hi + delta)
        active = following
    totals = []
    for (s, p, t, q, _), bounds in active.items():
        assert s is None and t is None
        totals.extend(x + profile["terminal"][q] - profile["terminal"][p] for x in bounds)
    return min(totals), max(totals)


def observed_cells(info, reference):
    """A skipped probe supplies no band. Retain all possibilities."""
    probes = dict(reference["probes"])
    return [(bisect_left(levels, probes[i]),) if i in probes else range(4)
            for i, levels in enumerate(info["levels"])]


def explain_reversal(info, index, row, replay_gap):
    """Report observed differences only. Block numbers start at one."""
    old, new = row["partial"], row["graded"]
    first = next(i for i, (k, j) in enumerate(zip(old["path"], new["path"], strict=True))
                 if k != j)
    # The only change in permitted actions at the same state is adding BF16.
    a, b = dict(old["probes"]), dict(new["probes"])
    assert all(a[i] == b[i] for i in a.keys() & b.keys() if i <= first)
    assert new["word"][first] == 3
    details = dict(image=info["test"][index][0], first_bf16=first + 1,
                   shared_replay_ns=list(replay_gap), first_band_difference=None)
    for i in sorted(a.keys() & b.keys()):
        thresholds = info["levels"][i]
        left, right = (bisect_left(thresholds, x) for x in (a[i], b[i]))
        if left != right:
            assert i > first
            details.update(first_band_difference=i + 1, values=[a[i], b[i]],
                           thresholds=thresholds, bands=[left, right],
                           modes=[old["word"][i], new["word"][i]])
            break
    return details


def compare_menus(info, rows):
    """Which live reversals require the two policies to see different bands?"""
    tables = info["tables"]
    free = [range(4)] * len(info["levels"])
    reports = []
    for capture, profile in enumerate(info["profiles"]):
        shared = price_range(profile, tables, free)
        split = price_range(profile, tables, free, feedback=True)
        assert split[0] <= shared[0] <= shared[1] <= split[1]
        gaps, required, ambiguous, sufficient = [], 0, 0, 0
        slower = visible = 0
        worst = None
        for index, row in enumerate(rows):
            old, new = row["partial"], row["graded"]
            gap = new["prices"][capture] - old["prices"][capture]
            cells = observed_cells(info, old)
            lo, hi = price_range(profile, tables, cells)
            assert shared[0] <= lo <= hi <= shared[1]
            lower, upper = price_range(profile, tables, cells, feedback=True)
            assert split[0] <= lower <= gap <= upper <= split[1]
            gaps.append(gap)
            if gap > 0:
                example = explain_reversal(info, index, row, (lo, hi))
                slower += new["time"] > old["time"]
                visible += int(example["first_band_difference"] is not None)
                if worst is None or gap > worst["gap_ns"]:
                    worst = dict(gap_ns=gap, **example)
                if hi <= 0:
                    required += 1
                elif lo > 0:
                    sufficient += 1
                else:
                    ambiguous += 1
        reports.append(dict(shared_ns=list(shared), split_ns=list(split),
                            live_ns=[min(gaps), max(gaps)], reversals=sum(x > 0 for x in gaps),
                            needs_feedback=required, shared_sufficient=sufficient,
                            inconclusive=ambiguous, observed_band_changes=visible,
                            slower_on_reversal=slower, worst_reversal=worst))
        assert reports[-1]["reversals"] == required + sufficient + ambiguous
    return reports


def check_small_example():
    """Compare the recurrence with all pairs of three-block traces."""
    profile = dict(start=0, options=[[0, 0], [1, 1]], terminal=[7, 0],
                   costs=[[[5, 6], [3, 5]], [[4, 9], [1, 3]], [[2, 8], [5, 1]]])
    tables = {}
    for name, threshold in (("partial", 1), ("graded", 3)):
        tables[name] = [(True, [(int(b < threshold), i + 1 if i < 2 else None)
                                for b in range(4)]) for i in range(3)]

    def traces(name):
        for bands in product(range(4), repeat=3):
            p, total, path = 0, 0, []
            for i, band in enumerate(bands):
                k = tables[name][i][1][band][0]
                total += profile["costs"][i][k][p]
                path.append(k)
                p = k
            yield bands, path, total + profile["terminal"][p]

    for cells in ([range(4)]*3, [(2,), range(4), (0,)]):
        for feedback in (False, True):
            values = []
            for a, first, before in traces("partial"):
                if not all(x in possible for x, possible in zip(a, cells, strict=True)):
                    continue
                for b, second, after in traces("graded"):
                    if all(a[i] == b[i] or (feedback and first[:i] != second[:i])
                           for i in range(3)):
                        values.append(after - before)
            assert price_range(profile, tables, cells, feedback=feedback) == (min(values), max(values))
