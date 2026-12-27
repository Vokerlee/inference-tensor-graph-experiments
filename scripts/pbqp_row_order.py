"""Reorder a closed, read-only rectangular FMA region in scheduled X86 MIR."""

from collections import Counter
import re


LOAD = re.compile(r" +(%\d+):vr256 = (VBROADCASTSSYrm|VMOVAPSYrm) ([^:]+) :: \(load .*")
FMA = re.compile(r" +(%\d+):vr256 = nofpexcept VFMADD231PSYr \1, (%\d+), (%\d+), implicit \$mxcsr")


def rectangle(text, rows, columns):
    """Match only the pinned straight-line loop body and preserve all other lines."""
    lines = text.splitlines(keepends=True)
    ops = [i for i, line in enumerate(lines) if "VFMADD231PSY" in line]
    if not ops or any(not FMA.fullmatch(lines[i].rstrip()) for i in ops):
        return None
    start, stop = min(ops), max(ops)+1
    while start and LOAD.fullmatch(lines[start-1].rstrip()):
        start -= 1
    region = lines[start:stop]
    left, right, use, accumulators = {}, {}, {}, set()
    for line in region:
        if m := LOAD.fullmatch(line.rstrip()):
            if "volatile" in line or "atomic" in line or "killed" in line:
                return None
            if m[1] in left or m[1] in right:
                return None
            (left if m[2] == "VBROADCASTSSYrm" else right)[m[1]] = line
        elif m := FMA.fullmatch(line.rstrip()):
            if m[1] in accumulators:
                return None
            accumulators.add(m[1])
            a, b = m[2], m[3]
            if a in right:
                a, b = b, a
            if a not in left or b not in right or (a, b) in use:
                return None
            use[a, b] = line
        else:
            return None
    if len(left) != rows or len(right) != columns or len(use) != rows*columns:
        return None
    if accumulators.intersection(set(left) | set(right)):
        return None
    for line in [*left.values(), *right.values()]:
        if set(re.findall(r"%\d+", LOAD.fullmatch(line.rstrip())[3])) & (
                set(left) | set(right) | accumulators):
            return None

    def pressure(schedule):
        remaining = Counter({x: columns for x in left})
        remaining.update({x: rows for x in right})
        active = set()
        peak = 0
        for line in schedule:
            if m := LOAD.fullmatch(line.rstrip()):
                active.add(m[1])
            else:
                m = FMA.fullmatch(line.rstrip())
                for reg in (m[2], m[3]):
                    assert reg in active
                    remaining[reg] -= 1
                    if remaining[reg] == 0:
                        active.remove(reg)
            peak = max(peak, len(active))
        assert not active and not any(remaining.values())
        return len(accumulators)+peak

    across_rows = list(right.values())
    for a in left:
        across_rows.append(left[a])
        across_rows.extend(use[a, b] for b in right)
    across_columns = list(left.values())
    for b in right:
        across_columns.append(right[b])
        across_columns.extend(use[a, b] for a in left)
    choices = {"native": region, "row": across_rows, "column": across_columns}
    assert all(Counter(v) == Counter(region) for v in choices.values())
    peaks = {key: pressure(v) for key, v in choices.items()}
    policy = min(peaks, key=peaks.get) if peaks["native"] > 16 else "native"
    return dict(pressure=peaks, selected=policy,
                variants={k: "".join(lines[:start] + v + lines[stop:]) for k, v in choices.items()})
