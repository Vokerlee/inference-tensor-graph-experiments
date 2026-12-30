"""Compile static alternatives to activation tests on the frozen TinyViT projection."""

import argparse
from hashlib import sha256
from itertools import combinations
from math import prod
import json
from pathlib import Path
from struct import unpack
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import networkx as nx
import numpy as np

from return_port import bank_cost


BASE = Path("reports/statistics/2026-12-30-tinyvit-return/tinyvit-return.json")
REPORT = Path("column-packets.json")
LANES = 128
FIELD = 16
BOX = 2 * 127


def region(url, start, size):
    if start < 0 or not 1 <= size <= 1 << 20:
        raise ValueError("unexpected weight range")
    end = start + size - 1
    for attempt in range(3):
        try:
            request = Request(f"{url}?offset={start}", headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
            })
            with urlopen(request, timeout=40) as response:
                actual = response.getheader("Content-Range", "")
                if response.status != 206 or not actual.startswith(f"bytes {start}-{end}/"):
                    raise ValueError(f"unexpected response range: {actual}")
                data = response.read(size + 1)
                if len(data) != size:
                    raise ValueError("truncated weight range")
                return data
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def capture(base):
    url = ("https://huggingface.co/timm/" + base["model"] + "/resolve/"
           + base["revision"] + "/model.safetensors")
    header_size, = unpack("<Q", region(url, 0, 8))
    raw = region(url, 8, header_size)
    header = json.loads(raw)
    blocks = []
    for index, previous in enumerate(base["blocks"]):
        name = f"stages.2.blocks.{index}.attn.qkv.weight"
        spec = header[name]
        assert spec["shape"] == [768, 256] and spec["dtype"] == "F32"
        start, end = spec["data_offsets"]
        payload = region(url, 8 + header_size + start, end - start)
        w = np.frombuffer(payload, "<f4").reshape(spec["shape"])
        step = np.max(np.abs(w), axis=1, keepdims=True) / np.float32(7)
        signed = np.rint(w / np.where(step == 0, 1, step)).clip(-7, 7).astype("i1")
        digest = sha256(signed.tobytes()).hexdigest()
        assert digest == previous["weight_digest"]
        rows = np.abs(signed.astype(np.int32)).reshape(768, 2, LANES)
        factors = np.maximum(1, np.gcd.reduce(rows, axis=2))
        blocks.append({
            "name": name, "weight_digest": digest, "range": [start, end],
            "masses": bank_cost(rows).tolist(),
            "nonunit": [[i, b, int(factors[i, b])]
                        for i, b in np.argwhere(factors != 1).tolist()],
        })
    return {"source": url, "header_sha256": sha256(raw).hexdigest(), "blocks": blocks}


def heights(sizes, bits):
    unit = 1 << (FIELD - bits)
    return (sizes + unit - 1) // unit


def cover(sizes, bits):
    """Match within a panel. Only edges touching an oversized column are needed."""
    high = heights(sizes, bits)
    bad = np.any(high > 1 << bits, axis=1).astype(int).tolist()
    possible = np.all(high[:, None, :] * high[None, :, :] <= 1 << (2 * bits), axis=2)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(sizes)))
    for i, j in combinations(range(len(sizes)), 2):
        if (bad[i] or bad[j]) and possible[i, j]:
            graph.add_edge(i, j, weight=bad[i] + bad[j])
    pairs = sorted(sorted(pair) for pair in nx.max_weight_matching(graph))
    used = {v for pair in pairs for v in pair}
    assert len(used) == 2 * len(pairs)
    left = [i for i in range(len(bad)) if bad[i] and i not in used]
    adjacent = sum(not possible[i, i + 1] for i in range(0, len(bad), 2))
    isolated = [v for v in left if not graph.degree(v)]
    return {"pairs": pairs, "left": left, "adjacent_failed": adjacent, "isolated": isolated}


def contiguous(sizes, bits):
    """Smallest maximum group width for a contiguous segmentation of the panel."""
    high = heights(sizes, bits).tolist()
    width = [0] + [None] * len(high)
    begin = [None] * len(width)
    for end in range(1, len(width)):
        first = second = 1
        for start in range(end - 1, -1, -1):
            first *= high[start][0]
            second *= high[start][1]
            limit = 1 << (bits * (end - start))
            if width[start] is None or max(first, second) > limit:
                continue
            cost = max(width[start], end - start)
            if width[end] is None or cost < width[end]:
                width[end], begin[end] = cost, start
    if width[-1] is None:
        return None
    groups = []
    cursor = len(high)
    while cursor:
        groups.append(cursor - begin[cursor])
        cursor = begin[cursor]
    assert sum(groups) == len(high) and max(groups) == width[-1]
    return groups[::-1]


def verify(upper, bits):
    """Round-trip boundary and central inputs for a pair or larger group."""
    unit = 1 << (FIELD - bits)
    bases = [(n + unit - 1) // unit for n in upper]
    assert prod(bases) <= 1 << (len(upper) * bits)
    for values in ([0] * len(bases), [n - 1 for n in upper],
                   [min(n, unit) - 1 for n in upper], [n // 2 for n in upper]):
        code = 0
        for value, radix in zip(values, bases):
            code = code * radix + value // unit
        for value in values:
            code = code * unit + value % unit
        assert code.bit_length() <= FIELD * len(upper)
        low = []
        for _ in values:
            code, digit = divmod(code, unit)
            low.append(digit)
        for value, radix, tail in zip(reversed(values), reversed(bases), low):
            code, top = divmod(code, radix)
            assert top * unit + tail == value
        assert code == 0


def panel(sizes):
    independent = int(np.any(sizes > 1 << FIELD, axis=1).sum())
    result = {"independent_failed": independent}
    for bits in (1, 4, 16):
        choice = cover(sizes, bits)
        for i, j in choice["pairs"]:
            for upper in sizes[[i, j]].T.tolist():
                verify(upper, bits)
        result[str(bits)] = choice
        if bits == 1:
            continue
        groups = contiguous(sizes, bits)
        if groups:
            offset = 0
            for length in groups:
                for upper in sizes[offset:offset + length].T.tolist():
                    verify(upper, bits)
                offset += length
        choice["contiguous"] = groups
    assert independent >= len(result["1"]["left"]) >= len(result["4"]["left"])
    assert len(result["4"]["left"]) >= len(result["16"]["left"])
    return result


def summarize(panels):
    answer = {"native_failed_columns": sum(p["independent_failed"] for p in panels)}
    for bits in ("1", "4", "16"):
        rows = [p[bits] for p in panels]
        summary = {
            "uncovered_columns": sum(len(r["left"]) for r in rows),
            "isolated_columns": sum(len(r["isolated"]) for r in rows),
            "failed_panels": sum(bool(r["left"]) for r in rows),
            "failed_native_pairs": sum(r["adjacent_failed"] for r in rows),
            "active_pairs": sum(len(r["pairs"]) for r in rows),
            "peak_active_pairs": max(len(r["pairs"]) for r in rows),
        }
        if bits != "1":
            feasible = [max(r["contiguous"]) for r in rows if r["contiguous"]]
            summary["failed_contiguous_panels"] = len(rows) - len(feasible)
            summary["max_width_if_feasible"] = max(feasible, default=None)
        answer[bits] = summary
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, help="Reuse the saved integer envelopes")
    args = parser.parse_args()
    base = json.loads(BASE.read_text())
    old = json.loads(args.replay.read_text()) if args.replay else None
    data = old["capture"] if old else capture(base)
    assert len(data["blocks"]) == len(base["blocks"]) == 6
    panels = []
    for block, baseline in zip(data["blocks"], base["blocks"]):
        assert block["weight_digest"] == baseline["weight_digest"]
        mass = np.asarray(block["masses"], dtype=np.int64)
        assert mass.shape == (768, 2) and 0 <= mass.min() <= mass.max() <= LANES * 7
        check = baseline["static"]["native"]
        assert np.any(mass > 258, axis=1).sum() == check["columns_needing_fallback"]
        assert mass.max() == check["largest_normalized_mass"]
        panels.extend(panel(BOX * rows + 1) for rows in mass.reshape(6, LANES, 2))
    report = {"capture": data, "panels": panels, "summary": summarize(panels)}
    if old:
        assert old == report
    else:
        REPORT.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
