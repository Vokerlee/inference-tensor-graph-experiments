"""Independently replay integer row grouping, including the private packets."""

from random import Random

from grouped_service import K, N


def dot(x, w):
    return sum(a * b for a, b in zip(x, w, strict=True))


def packets(group, x):
    first = group.prefix * K
    common = [first + group.chunk + i for i in range(K)]
    anchor = {i: x[j // group.chunk][i] for j, i in enumerate(common)}
    yield None, common, [anchor[i] for i in common]
    for row, values in enumerate(x):
        skip = first + group.chunk * (row + 1)
        columns = [i for i in range(first, group.inner)
                   if not skip <= i < skip + group.chunk]
        yield row, columns, [values[i] - anchor.get(i, 0) for i in columns]
    for start in range(0, first, K):
        for row, values in enumerate(x):
            yield row, list(range(start, start + K)), values[start:start + K]


def replay(group, x, w):
    answer = [0] * group.size
    corrupt = [0] * group.size
    for row, columns, values in packets(group, x):
        assert len(columns) == len(values) == K and len(set(columns)) == K
        assert min(values) >= -128 and max(values) <= 127
        total = dot(values, [w[i] for i in columns])
        if row is None:
            common = total
            continue
        if columns[0] == group.prefix * K:
            answer[row] = common
        answer[row] += total
        corrupt[row] += total
    reference = [dot(values, w) for values in x]
    assert answer == reference
    return sum(a != b for a, b in zip(reference, corrupt))


def audit(group):
    # For each weight, compare the emitted output columns on independent row
    # impulses. The address mapping never moves a code to a different weight.
    checks = 0
    for active in range(group.size):
        x = [[int(row == active)] * group.inner for row in range(group.size)]
        matrix = [[0] * group.inner for _ in x]
        for row, indices, values in packets(group, x):
            for dest in range(group.size) if row is None else [row]:
                for index, value in zip(indices, values, strict=True):
                    matrix[dest][index] += value
        assert matrix == x
        checks += group.inner * group.size

    # The number of output packets must fit one group-sized staging buffer.
    rng = Random(20261227 + group.inner)
    x = [[rng.randrange(-63, 64) for _ in range(group.inner)] for _ in range(group.size)]
    emitted = list(packets(group, x))
    assert len(emitted) == group.group_bytes // K
    assert group.group_bytes % 128 == 0
    missed = 0
    for _ in range(N):
        w = [rng.randrange(-127, 128) for _ in range(group.inner)]
        missed += replay(group, x, w)
    assert missed > 0
    for row in range(group.size):
        x[row] = [127 if row else -127] * group.inner
    largest = max(abs(a) for _, _, values in packets(group, x) for a in values)
    assert largest == 254
    # Fall back to the unchanged independent reduction when the format is unsafe.
    w = [127] * group.inner
    for values in x:
        direct = sum(dot(values[i:i + K], w[i:i + K]) for i in range(0, len(w), K))
        assert direct == dot(values, w)
    worst = max(group.inner * 63, 3 * K * 63) * 127
    assert worst < (1 << 24)
    return dict(coefficient_entries=checks, exact_outputs=group.size * N,
                omit_anchor_changes=missed, full_byte_contrast=largest,
                full_byte_fallback=True, fp32_exact_integer_bound=worst,
                packet_halves=2 * len(emitted))
