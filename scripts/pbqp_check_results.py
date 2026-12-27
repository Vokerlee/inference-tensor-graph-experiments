"""Recompute the headline results of the PCT decoder study from stored records.

Run with Python 3.10+ and the standard library only. This checks how the
published numbers follow from the archive. It does not rerun inference,
time an optimizer or repeat exhaustive enumeration.
"""

import json
from math import fsum
from pathlib import Path
from statistics import median

ARCHIVE = Path(__file__).resolve().parents[1] / "reports" / "statistics"
MODELS = ("taesd3", "taef1")


def load(group, name):
    path = ARCHIVE / f"2026-12-27-pbqp-{group}" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gain(candidate, control):
    assert len(candidate) == len(control) > 0
    return 100 * (1 - fsum(candidate) / fsum(control))


def balance(candidate, control):
    """Report the size of gains and losses and the effect of deleting one image."""
    differences = [b-a for a, b in zip(candidate, control, strict=True)]
    saved = fsum(max(0, d) for d in differences)
    lost = fsum(max(0, -d) for d in differences)
    baseline = fsum(control)
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    net = 100 * (saved-lost) / baseline
    assert abs(net-gain(candidate, control)) < 1e-10
    # Compare sums after dropping the same item from both lists.
    omitted = [100 * ((saved-lost)-d) / (baseline-b)
               for d, b in zip(differences, control, strict=True)]
    return (f"{wins}/{losses}/{len(candidate)-wins-losses} wins/losses/ties, "
            f"saved {saved:.6f}, lost {lost:.6f}, net {net:.2f}%, "
            f"omit one [{min(omitted):.2f}, {max(omitted):.2f}]%")


def exposure():
    studies = [
        ("confirmation", "adaptive_joint", ["dense", "sparse", "adaptive_separate"]),
        ("third", "exact", ["descent"]),
        ("domain", "photos_guided4", ["photos_descent", "photos_pairs"]),
        ("domain", "latents_guided4", ["latents_descent", "latents_pairs"]),
        ("prospective", load("prospective", "picked")["picked"],
         ["photos_pairs", "latents_guided4", "latents_descent"]),
    ]
    for archive, candidate, controls in studies:
        data = load(archive, "test")
        for control in controls:
            line = balance(data[candidate]["source"], data[control]["source"])
            print(f"{archive} {candidate} vs {control}: {line}")


def channels():
    seen = {}
    archived = 0
    has_eight = False
    for model in MODELS:
        census = load("census", f"{model}/census")
        distances = load("distance", f"{model}/distances")
        assert census["assignments_per_row"] == 9**9
        for rows in census["rows"].values():
            for record in rows:
                archived += 1
                key = record["problem"]
                row = distances[key]
                values = row["optimum"], row["pair"], row["local"]
                assert record["cost"] == values[0] <= values[1] <= values[2] == record["local"]
                assert seen.setdefault(key, values) == values
                if row["pair"] > row["optimum"]:
                    proof = row["witness"]
                    steps = [i for i, count in enumerate(proof["counts"]) if count]
                    assert min(steps) == len(proof["changes"]) >= 3
                    change = sum(proof["unary"].values()) + sum(e[2] for e in proof["edges"])
                    assert change == proof["net"] < 0
                    if key.startswith("2dd71081"):
                        assert steps == [8] and proof["counts"][8] == 3
                        has_eight = True
                        print("Eight-position witness:", key, "better assignments:", 3)
    assert has_eight
    singles = sum(a == c for a, _, c in seen.values())
    pairs = sum(a == b for a, b, _ in seen.values())
    assert (archived, len(seen), singles, pairs) == (264, 226, 196, 217)
    print(f"Channels: {archived} records, {len(seen)} distinct, {len(seen)-pairs} pair misses")


def timing():
    for model in MODELS:
        for group, method in [("repeated", "split"), ("reductions", "reduced")]:
            rounds = load(group, f"{model}/export")["records"]
            assert len(rounds) == 5
            outputs = {(r[k]["hash"], r[k]["assignments"])
                       for r in rounds for k in (method, "guided4")}
            assert len(outputs) == 1
            base = [r[method]["total"] for r in rounds]
            exact = [r["guided4"]["total"] for r in rounds]
            ratio = median(a/b for a, b in zip(base, exact, strict=True))
            print(f"{model} {method}: {median(base)/1e9:.2f} to {median(exact)/1e9:.2f} s, "
                  f"paired ratio {ratio:.2f}, file {next(iter(outputs))[0][:12]}")


def switches():
    fits = load("confirmation", "fits")
    scores = load("confirmation", "test")
    keys = ("dense", "sparse", "adaptive_separate", "adaptive_joint")
    assert all(fits[k]["bytes"] == 524108 and len(scores[k]["source"]) == 250 for k in keys)
    for k in keys[:-1]:
        value = gain(scores["adaptive_joint"]["source"], scores[k]["source"])
        print(f"Joint selection vs {k}: {value:.2f}%")
    sets = [r["scores"] for r in load("stability", "stability")["records"]]
    wins = sum(gain(s["joint"]["errors"], s["separate"]["errors"]) > 0 for s in sets)
    print(f"Refits beating independent switches: {wins}/{len(sets)}")


def selection():
    inputs, choice, fits, test = (load("prospective", name) for name in
                                  ("inputs", "picked", "fits", "test"))
    assert [r["index"] for r in inputs["selection"] + inputs["samples"]] == list(range(128))
    assert len(inputs["selection"]) == 8 and len(inputs["samples"]) == 120
    for field in ("image", "latent", "id"):
        rows = inputs["selection"] + inputs["samples"]
        assert len({r[field] for r in rows}) == 128
        assert all(g[field]["intersection"] == 0 for g in inputs["overlap"].values())
    errors = choice["deviations"]
    assert len(errors) == 6 and all(len(v) == 8 for v in errors.values())
    best = min(errors, key=lambda k: fsum(errors[k]))
    local = min((k for k in errors if not k.endswith("guided4")), key=lambda k: fsum(errors[k]))
    assert choice["picked"] == best and choice["best_local"] == local
    assert fits[best]["hash"] == choice["cli"]["sha256"]
    assert all(len(test[k]["source"]) == 120 for k in errors)
    print(f"Deployment: all {best}, local only {local}")
    for k in errors:
        value = gain(test[best]["source"], test[k]["source"])
        print(f"Selected vs {k}: {value:.2f}%")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the consistency checks are active.")
    channels()
    timing()
    switches()
    selection()
    exposure()
