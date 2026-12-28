"""Reprice partial-flag decisions against the paired physical execution records."""

from hashlib import sha256
import json

from layout_lookahead import offline, transitions
from layout_release import FLAGS, PROFILES, Release
from layout_release_test import feed


def verify(profile, calendar):
    name = profile.stem
    record = json.loads((FLAGS.parent/"execution"/profile.name).read_bytes())
    raw = profile.read_bytes()
    assert record["source"] == sha256(raw).hexdigest()
    data = json.loads(raw)
    model = name.split("-")[0]
    game = transitions(model, data["rows"], data["final_ns"])[:3]
    words = dict(data["words"])
    if calendar["witnesses"]:
        left, right = calendar["witnesses"][0]["words"]
        words.update(left=left, right=right)
    assert record["routes"].keys() == words.keys()
    for label, word in words.items():
        row = record["routes"][label]
        value, route = offline(*game, word)
        streamed = feed(Release(game, calendar), word)
        assert word == row["word"] and value == row["price_ns"]
        assert [x.implementation for x in streamed] == row["emitted"]
        assert list(route) == row["offline"] == row["emitted"]
        assert row["max_absolute_diff"] == [0]*10
        assert len(bytes.fromhex(row["digest"])) == 32
    if name == "axis-1-1":
        paths = record["routes"]
        for side in ("left", "right"):
            print(paths[side]["word"], "block 4", paths[side]["emitted"][3])
        assert [paths[k]["emitted"][3] for k in ("left", "right")] == [22, 18]
    return len(words)


if __name__ == "__main__":
    flags = json.loads(FLAGS.read_bytes())
    profiles = sorted(PROFILES.glob("*-?-?.json"))
    assert len(profiles) == 8
    cases = sum(verify(p, flags[p.stem]) for p in profiles)
    assert cases == 46
    print(cases, "recomputed routes and", 10*cases, "recorded tensor comparisons")
