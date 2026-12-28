"""Read only selected columns of the pinned public FLUX.1-schnell shard."""

import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyarrow.parquet import ParquetFile
import torch


REVISION = "faa32d849127af0f93e3bb774be811faaee30687"
URL = ("https://huggingface.co/datasets/AbstractPhil/flux-schnell-teacher-latents"
       f"/resolve/{REVISION}/data/train_512-00000.parquet")
SIZE = 671354572
COLUMNS = ["id", "latent", "image"]


SECOND_URL = URL.replace("00000.parquet", "00001.parquet")
SECOND_SIZE = 671998453


def fetch(partial, start, end, url, size):
    """Write a bounded byte range into a sparse temporary file."""
    assert 0 <= start < end <= size and end-start <= 128*1024**2
    # Redirect responses can be larger than a tiny metadata column.
    # Limit the transfer and verify the final body length separately.
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "3", "--max-time", "75",
        "--range", f"{start}-{end-1}", "--max-filesize", str(max(16384, end-start)), url,
    ], timeout=240)
    assert len(data) == end-start
    with partial.open("r+b") as stream:
        stream.seek(start)
        stream.write(data)
    return dict(start=start, end=end, sha256=hashlib.sha256(data).hexdigest())


def subset(*, second=False):
    return fetch_columns(*((SECOND_URL, SECOND_SIZE) if second else (URL, SIZE)))


def third_shard():
    return fetch_columns(URL.replace("00000.parquet", "00002.parquet"), 669717551)


def fetch_columns(url, size, columns=COLUMNS):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"selected.parquet"
        path.write_bytes(b"PAR1")
        spans = [fetch(path, size-65536, size, url, size)]
        with ParquetFile(path) as reader:
            meta = reader.metadata
            for index in range(meta.num_row_groups):
                group = meta.row_group(index)
                for k in range(group.num_columns):
                    entry = group.column(k)
                    if entry.path_in_schema.split(".")[0] not in columns:
                        continue
                    offset = entry.dictionary_page_offset or entry.data_page_offset
                    spans.append(fetch(path, offset, offset+entry.total_compressed_size, url, size))
                    assert sum(row["end"]-row["start"] for row in spans) < 160*1024**2
        with ParquetFile(path) as reader:
            table = reader.read(columns=columns)
    assert table.num_rows >= 72
    return table, dict(ranges=spans, revision=REVISION, rows=table.num_rows, url=url)


def pair(table, i):
    row = table.slice(int(i), 1).to_pylist()[0]
    latent = np.asarray(row["latent"], dtype=np.float16)
    assert latent.shape == (16, 64, 64) and np.isfinite(latent).all()
    data = row["image"]["bytes"]
    with Image.open(BytesIO(data)) as img:
        assert img.size == (512, 512)
        image = np.array(img.convert("RGB"))
    info = dict(index=int(i), id=int(row["id"]), image=hashlib.sha256(data).hexdigest(),
                latent=hashlib.sha256(latent.astype("<f2").tobytes()).hexdigest())
    z = torch.from_numpy(latent).float().unsqueeze(0)
    x = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)/255
    return z.contiguous(memory_format=torch.channels_last), x, info
