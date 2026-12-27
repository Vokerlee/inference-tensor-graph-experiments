"""Audit all eligible filter rays on the frozen development and transfer cohorts."""

from hashlib import sha256
import json
from pathlib import Path
from struct import unpack
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from dense_operand_certificate import certify
from paired_inverse import row_limits
from sd15_shapes import MODEL, REVISION as TRANSFER
from trained_spatial_precision import NAMES, REVISION, URL


def region(url, offset, size):
    if offset < 0 or not 1 <= size <= 600000:
        raise ValueError("outside the frozen range limit")
    span = f"bytes={offset}-{offset + size - 1}"
    for attempt in range(3):
        try:
            request = Request(url, headers={"Range": span})
            with urlopen(request, timeout=40) as response:
                actual = response.getheader("Content-Range", "")
                if response.status != 206 or not actual.startswith(span.replace("=", " ") + "/"):
                    raise ValueError("unexpected response range")
                data = response.read(size + 1)
                if len(data) != size:
                    raise ValueError("truncated range")
                return data
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def coded_layers(url, baseline=None):
    size, = unpack("<Q", region(url, 0, 8))
    raw = region(url, 8, size)
    header = json.loads(raw)
    header_digest = sha256(raw).hexdigest()
    if baseline:
        assert baseline["header"] == header_digest
    for name in NAMES:
        info = header[name]
        assert info["shape"] == [128, 128, 3, 3]
        kind = {"F32": "<f4", "F16": "<f2"}[info["dtype"]]
        start, end = info["data_offsets"]
        data = region(url, 8 + size + start, end - start)
        digest = sha256(data).hexdigest()
        if baseline:
            assert digest == baseline["layers"][name]["sha256"]
        weights = np.frombuffer(data, kind).astype(np.float64).reshape(info["shape"])
        step = np.abs(weights).max(axis=(1, 2, 3), keepdims=True) / 7
        assert np.isfinite(weights).all() and np.all(step > 0)
        codes = np.rint(weights / step).astype(np.int64)
        assert np.abs(codes).max() == 7
        peak = int(min(16, 32767 // np.abs(codes).sum(axis=(1, 2, 3)).max()))
        assert peak >= 1
        yield name, header_digest, digest, codes, peak


def inspect(url, revision, baseline=None):
    result = dict(revision=revision, header=None, layers={})
    for name, header, digest, codes, peak in coded_layers(url, baseline):
        result["header"] = header
        bounds = np.stack([row_limits(g, peak) for g in codes])
        cert = certify(codes)
        summary = dict(sha256=digest, codes=sha256(codes.astype("i1").tobytes()).hexdigest(),
                       peak=peak, rows=bounds.max(axis=0).tolist(),
                       second_failures=int((bounds[:, 1] >= 32768).sum()), proof=cert)
        result["layers"][name] = summary
        print(name, summary["rows"], cert.get("count"), cert.get("excludes"), flush=True)
    return result


def compact(value, depth=0):
    """Keep long lists and individual polynomial certificates on one line."""
    if not isinstance(value, dict) or depth >= 6:
        return json.dumps(value, separators=(",", ":"))
    pad = "  " * depth
    items = [pad + "  " + json.dumps(k) + ": " + compact(v, depth + 1)
             for k, v in value.items()]
    return "{\n" + ",\n".join(items) + "\n" + pad + "}"


def main():
    source = "reports/statistics/2026-12-27-winograd-carry/winograd-carry.json"
    baseline = json.loads(Path(source).read_text())
    development = inspect(URL, REVISION, baseline)
    uri = f"https://huggingface.co/{MODEL}/resolve/{TRANSFER}/vae/diffusion_pytorch_model.safetensors"
    transfer = inspect(uri, TRANSFER)
    hashes = {x["codes"] for x in development["layers"].values()}
    duplicate = [name for name, row in transfer["layers"].items() if row["codes"] in hashes]
    report = dict(development=development, transfer=transfer, duplicated=duplicate)
    Path("dense-operands.json").write_text(compact(report) + "\n")


if __name__ == "__main__":
    main()
