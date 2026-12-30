"""Fetch only the published Swin2SR x2 subpixel layer. Replay from signed codes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from broadcast_width import certify


URL = ("https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/resolve/"
       "cee1c923c6a37361c6e5650b65dcf4be821e5d52/model.safetensors")
RESULT = Path("swin2sr-broadcast.json")
CODES = Path("swin2sr-w4.i8")
SHAPE = (256, 64, 3, 3)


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


def fetch():
    size, = unpack("<Q", region(URL, 0, 8))
    raw = region(URL, 8, size)
    candidates = [(name, item) for name, item in json.loads(raw).items()
                  if item.get("shape") == list(SHAPE)]
    assert len(candidates) == 1, [name for name, _ in candidates]
    name, spec = candidates[0]
    assert "upsample" in name and spec["dtype"] == "F32"
    lo, hi = spec["data_offsets"]
    data = region(URL, 8 + size + lo, hi - lo)
    raw_weights = np.frombuffer(data, dtype="<f4").reshape(SHAPE)
    peak = np.max(np.abs(raw_weights), axis=(1, 2, 3), keepdims=True)
    assert np.isfinite(peak).all() and (peak > 0).all()
    weights = np.rint(raw_weights / (peak / np.float32(7))).clip(-7, 7).astype("i1")
    CODES.write_bytes(weights.tobytes())
    return {
        "url": URL, "name": name, "shape": list(SHAPE), "dtype": "F32",
        "tensor_offset": [lo, hi], "data_start": 8 + size,
        "header_sha256": sha256(raw).hexdigest(),
        "weights_sha256": sha256(data).hexdigest(),
        "codes_sha256": sha256(CODES.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, help="Directory holding the report and codes")
    args = parser.parse_args()
    saved = json.loads((args.replay / RESULT).read_text()) if args.replay else None
    source = saved["source"] if saved else fetch()
    codes = ((args.replay or Path.cwd()) / CODES).read_bytes()
    assert sha256(codes).hexdigest() == source["codes_sha256"]
    weights = np.frombuffer(codes, dtype="i1").reshape(SHAPE).astype(np.int64)
    report = {"source": source, **certify(weights)}
    if saved:
        assert saved == report
    else:
        RESULT.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
