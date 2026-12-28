"""Audit published-image errors separately from deviations from the FP32 decoder."""

from argparse import ArgumentParser
import json
from math import fsum, isclose
from pathlib import Path


ROOT = Path("reports/statistics")
SHARDS = {"third": 43019, "domain": 95213}
# Published-image gains and paired intervals in percent, then per-image wins.
CLAIMS = {
    "third": {
        "descent": (6.37, 4.74, 8.14, 215),
    },
    "domain": {
        "photos_descent": (-1.00, -2.59, 0.49, 120),
        "photos_pairs": (-5.50, -7.63, -3.72, 64),
    },
}


def read(shard, filename):
    folder = ROOT/f"2026-12-27-pbqp-{shard}"
    return json.loads((folder/f"{filename}.json").read_bytes())


def compare(candidate, baseline):
    assert len(candidate) == len(baseline) == 250
    gain = 1 - fsum(candidate)/fsum(baseline)
    wins = sum(a < b for a, b in zip(candidate, baseline, strict=True))
    return gain, wins


def bootstrap(shard, primary, scores):
    """Recreate the original paired index sequence using the pinned NumPy."""
    import numpy as np

    indices = np.random.default_rng(SHARDS[shard]).integers(0, 250, size=(20000, 250))
    for control, point in primary.items():
        key = candidate(shard, control)
        interval = point if shard == "third" else point["interval"]
        exact = np.asarray(scores[key]["source"])[indices].mean(axis=1)
        other = np.asarray(scores[control]["source"])[indices].mean(axis=1)
        limits = np.quantile(1-exact/other, [0.00625, 0.99375])
        np.testing.assert_allclose(limits, interval, rtol=0, atol=1e-12)


def candidate(shard, control):
    return "exact" if shard == "third" else control.split("_")[0]+"_guided4"


def verify(resample):
    samples = []
    for shard in SHARDS:
        scores, primary = read(shard, "test"), read(shard, "primary")
        samples.extend(read(shard, "inputs")["samples"])
        assert len(primary) == 4 and len(scores["fp32"]["deviation"]) == 250
        assert not any(scores["fp32"]["deviation"])
        for row in scores.values():
            for field in ("source", "deviation"):
                assert len(row[field]) == 250 and min(row[field]) >= 0
                assert isclose(fsum(row[field])/250, row[field+"_mean"], abs_tol=1e-12)

        if resample:
            bootstrap(shard, primary, scores)

        for control, point in primary.items():
            exact, base = scores[candidate(shard, control)], scores[control]
            g, wins = compare(exact["source"], base["source"])
            alt, other_wins = compare(exact["deviation"], base["deviation"])
            interval = point if shard == "third" else point["interval"]
            if shard == "domain":
                assert isclose(g, point["gain"], abs_tol=1e-12)
            if control in CLAIMS[shard]:
                observed = tuple(round(100*x, 2) for x in (g, *interval))
                assert (*observed, wins) == CLAIMS[shard][control]
                assert round(100*alt, 2) != observed[0]
            print(shard, control, f"source {100*g:.2f}% ({wins}/250)",
                  f"FP32 {100*alt:.2f}% ({other_wins}/250)")
    assert len(samples) == 500
    for field in ("id", "image", "latent"):
        assert len({row[field] for row in samples}) == 500


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="recompute all eight intervals")
    verify(parser.parse_args().bootstrap)
