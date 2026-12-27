"""Replay a format-preserving deployment choice on recorded image errors.

Fit each file once. Score the compression candidates against the FP32
decoder on a disjoint window of eight generator inputs. Only the audit
uses reference RGB data. Enumerate cyclic windows to expose dependence
on that window, without treating overlapping resamples as new evidence.
"""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, median

METHODS = ("descent", "pairs", "guided4")
WINDOW = 8


def read(root, family, name):
    return json.loads((root / ("2026-12-27-pbqp-" + family) / (name + ".json")).read_text())


def evaluate(scores, keys, selection):
    """Choose one file with no access to the held-out RGB targets."""
    reference = scores["fp32"]
    n = len(reference["source"])
    audit = sorted(set(range(n)).difference(selection))
    assert len(audit) == n - WINDOW and len(selection) == WINDOW

    def choose(metric):
        return min(keys, key=lambda k: fsum(scores[k][metric][i] for i in selection))

    picked = choose("deviation")
    labelled = choose("source")
    losses = {k: mean(scores[k]["source"][i] for i in audit) for k in keys}
    best = min(keys, key=losses.get)
    return dict(picked=picked, labelled=labelled, best=best, errors=losses,
                excess=losses[picked] / losses[best] - 1,
                reader_ms=fsum(scores[k]["ms"][i] for k in ("fp32", *keys) for i in selection))


def case(scores, prefix="", *, all_files=False):
    keys = [k for k in scores if k != "fp32"] if all_files else [prefix + k for k in METHODS]
    n = len(scores["fp32"]["source"])
    assert n in (125, 250)
    for k in ("fp32", *keys):
        for metric in ("source", "deviation", "ms"):
            series = scores[k][metric]
            assert len(series) == n and all(isfinite(x) and x >= 0 for x in series)
    trials = [evaluate(scores, keys, [(start+i) % n for i in range(WINDOW)]) for start in range(n)]
    plans = {
        "no_rgb": [r["errors"][r["picked"]] for r in trials],
        "with_rgb": [r["errors"][r["labelled"]] for r in trials],
        "oracle": [r["errors"][r["best"]] for r in trials],
        **{k: [r["errors"][k] for r in trials] for k in keys},
    }
    # Each input is omitted equally often. The mean test error of a
    # fixed file must equal its mean over the original archive.
    for k in keys:
        assert abs(mean(plans[k]) - mean(scores[k]["source"])) < 1e-14
    oracle = mean(plans["oracle"])
    return dict(n=n, primary=trials[0], window_count=len(trials),
                mean_error={k: mean(v) for k, v in plans.items()},
                relative_excess={k: mean(v) / oracle - 1 for k, v in plans.items()},
                choices={k: sum(t["picked"] == k for t in trials) for k in keys},
                oracle_hits=sum(t["picked"] == t["best"] for t in trials),
                max_excess=max(t["excess"] for t in trials),
                median_reader_ms=median(t["reader_ms"] for t in trials))


def replay(root):
    third = read(root, "third", "test")
    fourth = read(root, "domain", "test")
    result = {"epyc7763": case(read(root, "challengers", "pairs/test"))}
    for prefix in ("photos", "latents"):
        result["epyc9v45_" + prefix] = case(fourth, prefix + "_")
    result["epyc9v45_all"] = case(fourth, all_files=True)
    matched = {}
    records = read(root, "backend", "records")["records"]
    for cohort, family, original in [("third", "third", third), ("fourth", "domain", fourth)]:
        samples = read(root, family, "inputs")["samples"][::2]
        current = read(root, "backend", cohort + "-inputs")["samples"]
        assert [dict(x, index=i) for i, x in enumerate(samples)] == current
        scores = read(root, "backend", cohort + "-test")
        for backend in ("normal", "fallback"):
            result[cohort + "_" + backend] = case(scores, backend + "_")
        old = read(root, family, "fits")
        details = {}
        for mode in METHODS:
            key = "photos_" + mode if cohort == "fourth" else ("exact" if mode == "guided4" else mode)
            if key not in old:
                continue
            before = original[key]["source"][::2]
            after = scores["normal_" + mode]["source"]
            details[mode] = dict(
                same_file=old[key].get("hash", old[key].get("file_hash")) == records["normal_" + mode]["hash"],
                previous=mean(before), replay=mean(after),
                maximum_absolute_difference=max(abs(x-y) for x, y in zip(before, after, strict=True)))
        matched[cohort] = details
    return dict(validation_inputs=WINDOW, cases=result, matched=matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    report = replay(args.archive)
    (args.output / "selection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
