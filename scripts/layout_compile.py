"""Compress certified decision tables and check every defined leaf."""

from collections import Counter
import json
from itertools import product
from pathlib import Path
import random
import sys
import time

from layout_lookahead import compile_policy, dispatch, offline, transitions


LEAF_LIMIT = 128
MISSING = 65535


def compress(policy, h, size):
    nodes, index = [], {}

    def collapse(children):
        defined = set(children)-{MISSING}
        if not defined:
            return MISSING
        if len(defined) == 1 and min(defined) < LEAF_LIMIT:
            return min(defined)
        if children not in index:
            index[children] = LEAF_LIMIT+len(nodes)
            nodes.append(children)
        return index[children]

    roots = []
    for i, stage in enumerate(policy):
        length = min(len(policy)-i, h+1)

        def encode(p, prefix):
            if len(prefix) == length:
                action = stage.get((p, prefix))
                if action is None:
                    return MISSING
                _, f, label = action
                return 2*label+f
            return collapse(tuple(encode(p, prefix+(m,)) for m in range(size)))

        for p in (0, 1):
            roots.extend(encode(p, (m,)) for m in range(size))
    assert len(nodes)+LEAF_LIMIT < MISSING
    return roots, nodes


def read(roots, nodes, size, i, p, word):
    code = roots[(2*i+p)*size+word[0]]
    j = 0
    while code >= LEAF_LIMIT:
        assert code != MISSING
        j += 1
        code = nodes[code-LEAF_LIMIT][word[j]]
    return code//2, code%2, j


def summarize(path, dest, nwords=4096):
    name = path.name.split("-")[0]
    record = json.loads(path.read_bytes())
    layers, terminal, start, _, _ = transitions(name, record["rows"], record["final_ns"])
    size, h = len(layers[0][0]), record["h"]
    before = time.perf_counter_ns()
    for d in range(h+1):
        table = compile_policy(layers, terminal, start, d)
        assert bool(table) == (d == h)
    roots, nodes = compress(table, h, size)
    compile_ns = time.perf_counter_ns()-before
    dense = []
    for i, stage in enumerate(table):
        for (p, word), (_, f, k) in stage.items():
            assert read(roots, nodes, size, i, p, word)[:2] == (k, f)
        for p in (0, 1):
            for word in product(range(size), repeat=min(h+1, len(table)-i)):
                action = stage.get((p, word))
                dense.append(255 if action is None else 2*action[2]+action[1])
    rng = random.Random(1314)
    words = [tuple(rng.randrange(size) for _ in layers) for _ in range(nwords)]
    examined = Counter()
    output = dest/(path.stem+".in")
    with output.open("w") as buf:
        def line(*values):
            print(*values, file=buf)

        line(len(layers), size, start, h, len(nodes), len(dense), nwords, *terminal)
        line(*roots)
        for node in nodes:
            line(*node)
        line(*dense)
        for layer in layers:
            for state in layer:
                for edges in state:
                    for f in (0, 1):
                        line(*next(((cost, k) for cost, g, k in edges if f == g), (-1, 0)))
        for word in words:
            p = start
            indices = []
            for i in range(len(layers)):
                k, p, needed = read(roots, nodes, size, i, p, word[i:])
                indices.append(k)
                examined[needed] += 1
            assert indices == dispatch(table, start, word, h)
            line(*word, *indices, offline(layers, terminal, start, word)[0])
    return dict(h=h, dense_bytes=len(dense), checked=sum(map(len, table)),
                packed_bytes=2*(len(roots)+len(nodes)*size), nodes=len(nodes),
                reads=dict(examined), compile_ns=compile_ns)


def main(source, dest):
    dest.mkdir(exist_ok=True)
    records = {p.stem:summarize(p, dest) for p in sorted(source.glob("*.json"))}
    assert len(records) == 8
    (dest/"tables.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
