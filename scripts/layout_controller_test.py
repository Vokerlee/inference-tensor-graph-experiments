"""Verify every one-bit deviation in each profile against explicit cut sets."""

from collections import Counter
import json
from pathlib import Path
import sys

from layout_backlog import count
from layout_cuts import extend
from layout_lookahead import offline, transitions
from layout_stream import Dispatcher


def words(layers, nominal):
    yield tuple(nominal)
    for i, t in enumerate(layers):
        for k in range((len(t[0])-1).bit_length()):
            word = list(nominal)
            word[i] ^= 1 << k
            if word[i] < len(t[0]):
                yield tuple(word)


def oracle(layers, final, start, candidates):
    """For each revealed prefix intersect optimal layouts at every earlier cut."""
    common = {}
    for word in candidates:
        prefix = [(None, 0) if start else (0, None)]
        for t, m in zip(layers, word, strict=True):
            prefix.append(extend(t, prefix[-1], m))
        suffix = final
        for i in reversed(range(len(word))):
            prices = [(c+suffix[p], p) for p, c in enumerate(prefix[i+1]) if c is not None]
            best = min(prices)[0]
            options = {p for cost, p in prices if cost == best}
            for read in range(i+1, len(word)+1):
                common.setdefault((word[:read], i), {0, 1}).intersection_update(options)
            suffix = extend(layers[i], suffix, word[i], True)
    return common


def trial(args, nominal):
    ctl = Dispatcher(*args, nominal=nominal, budget=1)
    candidates = list(words(args[0], nominal))
    common = oracle(*args, candidates)
    delays = Counter()
    for word in candidates:
        ctl.reset()
        actions = [e for m in word for e in ctl.feed(m)]
        assert ctl.finish() == offline(*args, word)[0] and len(actions) == len(word)
        read, state = 0, args[2]
        for i, event in enumerate(actions):
            read = next(j for j in range(max(read, i+1), len(word)+1) if common[word[:j], i])
            assert event.block == i+1 and event.read == read
            assert event.layout in common[word[:read], i]
            assert (event.cost_ns, event.layout, event.kernel) in args[0][i][state][word[i]]
            state = event.layout
        delays[max(e.read-e.block for e in actions)] += 1
    assert delays == count(*args, nominal, 1)["peak"]
    ctl.reset()
    ctl.feed(nominal[0] ^ 1)
    try:
        ctl.feed(nominal[1] ^ 1)
    except ValueError as exc:
        assert "budget exceeded" in str(exc)
    else:
        raise AssertionError("accepted a second deviation")
    assert ctl.read == 1 and ctl.remaining == 0
    for m in nominal[1:]:
        ctl.feed(m)
    assert ctl.finish() == offline(*args, (nominal[0] ^ 1, *nominal[1:]))[0]
    return dict(delays)


def main(folder):
    profiles = {}
    for path in sorted(folder.glob("*.json")):
        capture = json.loads(path.read_bytes())
        name = path.stem.split("-")[0]
        args = transitions(name, capture["rows"], capture["final_ns"])[:3]
        profiles[path.stem] = {k: trial(args, capture["words"][k]) for k in ("0", "25", "50", "100")}
        print(path.stem, profiles[path.stem])
    assert len(profiles) == 8
    Path("controller.json").write_text(json.dumps(profiles, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
