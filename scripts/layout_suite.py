"""Minimum complete input suites for kernel emissions in packed dispatch tables."""

from collections import Counter, defaultdict, deque

from layout_message_table import INVALID


SOURCE = (-1, 0)


def transitions(table):
    """Keep only transitions occurring on some complete accepted stream."""
    live = {0}
    edges = {}
    for i in reversed(range(table.depth)):
        rows, following = set(), live
        count = (table.offset[i+1]-table.offset[i])//(2*table.alphabet)
        for state in range(count):
            for symbol in range(table.alphabet):
                kernel, target = table.step(i, state, symbol)
                if kernel != INVALID and target in following:
                    edges[i, state, symbol] = (i+1, target)
                    rows.add(state)
        live = rows
    # The compiler constructs states by forward reachability. Verify this
    # independently before assigning a unit to every emitted transition.
    assert live == set(range(table.count))
    for msg in range(table.count):
        edges[-1, 0, msg] = (0, msg)
    reached = {SOURCE}
    for key in sorted(edges):
        assert key[:2] in reached
        reached.add(edges[key])
    return edges


def trace(msg, word, edges):
    state = SOURCE
    for value in (msg, *word):
        edge = (*state, value)
        yield edge
        state = edges[edge]


def minimum_suite(table):
    edges = transitions(table)
    end = (table.depth, 0)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for e in sorted(edges):
        outgoing[e[:2]].append(e)
        incoming[edges[e]].append(e)

    # Cover all arcs by complete paths, then reduce their total flow.
    flow = Counter()
    for e in edges:
        if flow[e]:
            continue
        flow[e] = 1
        v = e[:2]
        while v != SOURCE:
            p = min(incoming[v], key=flow.__getitem__)
            flow[p] += 1
            v = p[:2]
        v = edges[e]
        while v != end:
            p = min(outgoing[v], key=flow.__getitem__)
            flow[p] += 1
            v = edges[p]

    while True:
        previous = {SOURCE: None}
        queue = deque([SOURCE])
        while queue and end not in previous:
            v = queue.popleft()
            for e in outgoing[v]:
                u = edges[e]
                if flow[e] > 1 and u not in previous:
                    previous[u] = (v, e, -1)
                    queue.append(u)
            for e in incoming[v]:
                u = e[:2]
                if u not in previous:
                    previous[u] = (v, e, 1)
                    queue.append(u)
        if end not in previous:
            break
        v, path = end, []
        while v != SOURCE:
            v, edge, delta = previous[v]
            path.append((edge, delta))
        change = min(flow[e]-1 for e, d in path if d == -1)
        for e, d in path:
            flow[e] += d*change

    suite = []
    while any(flow[e] for e in outgoing[SOURCE]):
        stream = []
        v = SOURCE
        while v != end:
            e = next(e for e in outgoing[v] if flow[e])
            flow[e] -= 1
            stream.append(e[2])
            v = edges[e]
        suite.append((stream[0], tuple(stream[1:])))
    assert not any(flow.values())
    verify(table, suite, previous)
    return suite, sorted(previous)


def verify(table, suite, cut):
    """Check a path cover and matching predecessor-closed cut, without flow search."""
    edges = transitions(table)
    cut = set(cut)
    assert SOURCE in cut and (table.depth, 0) not in cut
    assert cut <= {e[:2] for e in edges}
    assert all(v not in cut or e[:2] in cut for e, v in edges.items())
    leaves = sum(e[:2] in cut and v not in cut for e, v in edges.items())
    assert len(suite) == leaves
    covered = {e for msg, word in suite for e in trace(msg, word, edges)}
    assert all(len(word) == table.depth for _, word in suite)
    assert covered == set(edges)
    return len(edges)-table.count


def tested(table, suite):
    edges = transitions(table)
    return len({e for msg, word in suite for e in trace(msg, word, edges) if e[0] >= 0})
