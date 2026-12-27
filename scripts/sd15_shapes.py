"""Fetch only the bounded tensor directory of the pinned SD 1.5 UNet."""

from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "f03de327dd89b501a01da37fc5240cf4fdba85a1"
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SOURCE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/unet"
WEIGHTS = "diffusion_pytorch_model.fp16.safetensors"


def tensor_directory():
    def section(start, size):
        end = start + size - 1
        request = Request(f"{SOURCE}/{WEIGHTS}?start={start}",
                          headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=40) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end}/"):
                raise ValueError("Exact range service unavailable")
            raw = response.read(size)
            assert len(raw) == size
            return raw

    size = int.from_bytes(section(0, 8), "little")
    assert 0 < size <= 512 * 1024
    header = section(8, size)
    data = json.loads(header)
    return header, {name: row["shape"] for name, row in data.items() if name != "__metadata__"}


def main():
    with urlopen(f"{SOURCE}/config.json", timeout=30) as response:
        config = response.read(8192)
    header, shapes = tensor_directory()
    manifest = dict(revision=REVISION, weights=WEIGHTS, config=json.loads(config),
                    config_sha256=sha256(config).hexdigest(),
                    header_sha256=sha256(header).hexdigest(), shapes=shapes)
    Path("sd15-shapes.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
