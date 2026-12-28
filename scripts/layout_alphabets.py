"""Audit fixed repertoires of legal precision masks on each price capture."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY, ROOT, optima
from layout_backlog import count, exhaustive
from layout_lookahead import transitions
from layout_message_windows import Window, separation


def panel():
    for path in sorted(REPLAY.glob("*-?-?.json")):
        yield path.stem, path.stem.split("-")[0], json.loads(path.read_bytes())
    for path in sorted((ROOT/"chronology").glob("*-?.json")):
        for i, item in enumerate(json.loads(path.read_bytes())["captures"]):
            yield f"later-{path.stem}-{i}", path.stem.split("-")[0], item


def restrict(game, letters):
    layers, end, start = game
    return [[[row[j] for j in letters] for row in table] for table in layers], end, start


def details(game, letters, independent):
    restricted = restrict(game, letters)
    counts = count(*restricted)["peak"]
    assert sum(counts.values()) == len(letters)**len(game[0])
    delay = max(counts)
    policy = Advice(restricted)
    if independent:
        assert counts == exhaustive(*restricted)["peak"]
    result = dict(peak=delay, messages=policy.count)
    if len(letters) == 2:
        result["histogram"] = counts
        if delay:
            window = Window(policy, delay-1)
            words = window.clique(window.start)[:2]
            assert len(words) == 2
            forced = [optima(restricted, w)[1] for w in words]
            assert separation(*words, *forced) == delay-1
            result["conflict"] = ["".join(str(letters[x]) for x in w) for w in words]
            window.needs.cache_clear()
        window = Window(policy, delay)
        assert window.count == 1
        window.needs.cache_clear()
    return result


def catalogue(game, original):
    size = len(game[0][0][0])
    assert size in (4, 8)
    data = {}
    for k in range(1, size+1):
        for letters in combinations(range(size), k):
            independent = original and k == 2 and letters == (0, size-1)
            row = details(game, letters, independent)
            for subset in combinations(letters, k-1):
                if subset:
                    for key in ("peak", "messages"):
                        assert data[subset][key] <= row[key]
            data[letters] = row
    return {"".join(map(str, key)): value for key, value in data.items()}


def summarize(report):
    grouped = {kind: Counter() for kind in ("axis", "mobile")}
    for name, rows in report.items():
        kind = name.removeprefix("later-").split("-")[0]
        full = "01234567" if kind == "axis" else "0123"
        pair = full[0] + full[-1]
        h = rows[full]["peak"]
        h2 = rows[pair]["peak"]
        grouped[kind][h, h2] += 1
        worst = min(len(k) for k, v in rows.items() if v["peak"] == h)
        print(name, "full", h, "whole", h2, rows[pair]["messages"],
              "min letters", worst, "pairs with full delay",
              sum(len(k) == 2 and v["peak"] == h for k, v in rows.items()), flush=True)
        if name.startswith("axis"):
            print([(ab, rows[ab]) for ab in ("07", "04", "06")], flush=True)
    print(grouped)


def main():
    report = {}
    for name, kind, item in panel():
        game = transitions(kind, item["rows"], item["final_ns"])[:3]
        report[name] = catalogue(game, not name.startswith("later-"))
    assert len(report) == 32
    summarize(report)
    raw = json.dumps(report, indent=2)+"\n"
    if len(sys.argv) > 1:
        assert raw == Path(sys.argv[1]).read_text()
    else:
        Path("alphabets.json").write_text(raw)


if __name__ == "__main__":
    main()
