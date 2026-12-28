"""Audit complete valid-entry coverage, optimality and expected random coverage."""

from collections import Counter
from hashlib import sha256
import json
from math import expm1, fsum, log1p
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_lookahead import offline, transitions
from layout_message_table import Decoder, compile_image
from layout_suite import SOURCE, tested, transitions as arcs, verify


def usage(table):
    # Every word has a unique accepted message (checked separately by
    # layout_message_table). Complete paths therefore have equal weight.
    edges = arcs(table)
    start, end = Counter({SOURCE: 1}), Counter({(table.depth, 0): 1})
    for e in sorted(edges):
        start[edges[e]] += start[e[:2]]
    for e in sorted(edges, reverse=True):
        end[e[:2]] += end[edges[e]]
    counts = {e: start[e[:2]]*end[v] for e, v in edges.items() if e[0] >= 0}
    total = table.alphabet**table.depth
    assert start[table.depth, 0] == end[SOURCE] == total
    assert min(counts.values()) > 0
    for i in range(table.depth):
        assert sum(c for e, c in counts.items() if e[0] == i) == total
    return counts, total


def check(path, root):
    data = json.loads(path.read_bytes())
    report = json.loads((root/path.name).read_bytes())
    game = transitions(path.stem.split("-")[0], data["rows"], data["final_ns"])[:3]
    policy = Advice(game)
    image = compile_image(policy)
    assert sha256(path.read_bytes()).hexdigest() == report["source"]
    assert sha256(image).hexdigest() == report["decoder"]
    table = Decoder(image)
    suite = []
    for i, record in enumerate(report["records"]):
        word = tuple(map(int, record["word"]))
        code = record["message"]
        assert policy.encode(word) == code
        cost, plan = offline(*game, word)
        assert cost == record["price_ns"]
        assert record["emitted"] == list(table.stream(word, code)) == record["offline"] == plan
        assert record["image"] == i % 10 and record["max_absolute_diff"] == [0]
        assert len(bytes.fromhex(record["digest"])) == 32
        suite.append((code, word))
    assert len(set(suite)) == len(suite)
    complete = verify(table, suite, [tuple(v) for v in report["cut"]])
    partial = tested(table, [(policy.encode(w), w) for w in policy.witnesses()])
    counts, total = usage(table)
    assert len(counts) == complete
    # Independent uniform words sampled with replacement. This does not
    # assume that different entries within the same plan are independent.
    def hit(c):
        return 1.0 if c == total else -expm1(len(suite)*log1p(-c/total))
    expected = fsum(hit(c) for c in counts.values())
    rare = min(counts.values())
    print(path.stem, "coverage", len(suite), partial, complete, "expected", round(expected, 3),
          "rarest", rare, total, "hit", hit(rare))
    return len(suite), partial, complete


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = [check(path, root) for path in sorted(REPLAY.glob("*-?-?.json"))]
    assert len(rows) == 8
    totals = tuple(map(sum, zip(*rows)))
    print("verified plans and covered entries", totals)
    assert totals == (1764, 629, 5440)
