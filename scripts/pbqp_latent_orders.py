"""Run the unchanged order library on a generated, decoder-only calibration."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_direct import SelectCodes
from pbqp_flux_columns import SIZE, URL, fetch_columns
from pbqp_order_race import library, record
from pbqp_order_writer import write
from pbqp_parallel_fits import route
from pbqp_preview import architecture
from pbqp_transfer import producer
from pbqp_volume_trial import Ordered


def calibration():
    root = Path(__file__).resolve().parents[1]
    reference = root / "reports/statistics/2026-12-27-pbqp-alphabet/inputs.json"
    pilot = json.loads(reference.read_text())["pilot"]
    table, metadata = fetch_columns(URL, SIZE, ["latent"])
    rows = np.array([r["latent"] for r in table.slice(0, 8).to_pylist()], dtype="<f2")
    assert rows.shape == (8, 16, 64, 64) and np.isfinite(rows).all()
    hashes = [sha256(row.tobytes()).hexdigest() for row in rows]
    assert hashes == [r["latent"] for r in pilot]
    return torch.from_numpy(rows).float()[:, :, 24:40, 24:40].contiguous(), hashes, metadata


class Capture(Ordered):
    def __init__(self):
        super().__init__("volume")
        self.fixed = library()
        self.rows = []

    def __call__(self, codes, steps, gram, cross, tables, probe):
        target = super().__call__(codes, steps, gram, cross, tables, probe)
        data = record(tables, producer(codes, steps, gram), target, self.fixed)
        self.rows.append({key: data[key] for key in ("counts", "volume", "order")})
        print("Verified layer", len(self.rows), flush=True)
        return target


@torch.inference_mode()
def main(models, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir()
    arch = architecture(models, "taef1", decoder_only=True)
    net = arch.TAESD(None, str(models / "taef1_decoder.pth")).eval()
    z, hashes, source = calibration()
    plan = Capture()
    direct = {1: SelectCodes("libquartet.so", method="ball", threads=1)}
    with ThreadPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        trial = write("latents", net, arch, z, dest, "taef1", verify=True,
                      fit_method=route("orders", direct, pool), plan=plan)
    assert len(plan.rows) == 33 and all(len(r["volume"]) == 64 for r in plan.rows)
    result = dict(library=plan.fixed.tolist(), current=plan.rows, inputs=hashes, source=source,
                  file=trial["hash"], tables=plan.costs.hexdigest(), decisions=trial["assignments"])
    (dest / "latent.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
