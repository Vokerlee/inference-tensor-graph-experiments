"""Audit the effect of repeat selection on the four-model comparisons.

Run with Python 3.12 and no third-party packages. Accept the path to the
transfer data, including an extracted copy of the verification archive.
"""
from collections import defaultdict
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

DATA = Path("reports/statistics/2026-12-28-layout-dispatch/transfer")
NETWORKS = ("mobile", "convnext", "resmlp", "deit")
TRIALS = {
    # Reference, alternative, summary key, inputs per class, shuffled repeats.
    "bands": ("partial", "graded", "graded_vs_partial", 30, 2),
    "binary": ("local", "compiled", "compiled_vs_local", 50, 3),
    "control": ("eager", "live", "eager_over_live", 10, 3),
}


def bounds(pairs):
    """Choose one measured time per method and image independently."""
    low = median(min(x) / max(y) for x, y in pairs)
    high = median(max(x) / min(y) for x, y in pairs)
    return low, high


def check_bounds():
    """Compare the two endpoints with all selections on a tiny example."""
    for samples in (2, 3):
        pairs = [([9, 7], [5, 12]), ([2, 8], [2, 4]), ([3, 5], [6, 9])][:samples]
        values = [[x / y for x, y in product(a, b)] for a, b in pairs]
        medians = [median(choice) for choice in product(*values)]
        assert bounds(pairs) == (min(medians), max(medians))


def compare(source, trial):
    base, alternative, _, count, repeats = TRIALS[trial]
    per_class = defaultdict(list)
    by_round = [[] for _ in range(repeats)]
    pairs, swapped, ratios = [], [], []
    complete_wins = complete_losses = separated = 0

    with gzip.open(source, "rt") as stream:
        for record in map(json.loads, stream):
            label, rounds = record[1], record[-1]
            assert len(rounds) == repeats
            if trial != "control":
                rounds = [{k: entry[0] for k, entry in r.items()} for r in rounds]
            x = [r[base] for r in rounds]
            y = [r[alternative] for r in rounds]
            assert min(x + y) > 0
            pairs.append((x, y))
            ratio = median(x) / median(y)
            ratios.append(ratio)
            per_class[label].append(ratio)
            order = [list(r).index(base) < list(r).index(alternative) for r in rounds]
            if len(set(order)) == 2:
                swapped.append(ratio)
            for column, a, b in zip(by_round, x, y, strict=True):
                column.append(a / b)
            complete_wins += all(a > b for a, b in zip(x, y, strict=True))
            complete_losses += all(a < b for a, b in zip(x, y, strict=True))
            separated += min(x) > max(y)
    assert len(per_class) == 10 and all(len(v) == count for v in per_class.values())
    class_ratios = [median(v) for v in per_class.values()]
    lo, hi = bounds(pairs)
    assert lo <= median(ratios) <= hi
    assert all(lo <= median(v) <= hi for v in by_round)
    assert separated <= complete_wins <= len(ratios) - complete_losses
    return dict(paired=round(median(ratios), 5), images=len(ratios),
                rounds=[round(median(v), 5) for v in by_round],
                all_wins=complete_wins, all_losses=complete_losses,
                separated_wins=separated, order_changed=len(swapped),
                order_changed_median=round(median(swapped), 5) if swapped else None,
                class_medians=[round(v, 5) for v in (min(class_ratios), max(class_ratios))],
                selection_bounds=[round(v, 5) for v in (lo, hi)])


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    check_bounds()
    published = json.loads((root / "summary.json").read_bytes())
    output = {}
    for trial, (_, _, key, _, _) in TRIALS.items():
        output[trial] = {}
        for net in NETWORKS:
            result = compare(root / trial / (net + ".jsonl.gz"), trial)
            assert result["paired"] == published[trial][net][key]["ratio"]
            output[trial][net] = result
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
