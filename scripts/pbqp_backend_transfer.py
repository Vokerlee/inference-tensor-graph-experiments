"""Cross the fitting backend with the same two image samples.

This is a diagnostic on previously examined data. The reader always
uses the same oneDNN backend, independently of how the file was fitted.
"""

import ctypes
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_expand import prepared
from pbqp_filter_runtime import configure
from pbqp_flux_columns import URL, fetch_columns, pair, third_shard
from pbqp_generated import compare
from pbqp_order_writer import write
from pbqp_preview import architecture

MODES = ("descent", "pairs", "guided4")


def refit(arch, models, dest, net, name):
    records = {}
    z = net.encoder(inputs(models, CALIBRATION))
    for backend, enabled in (("normal", True), ("fallback", False)):
        folder = dest/backend
        folder.mkdir()
        # Freeze the encoded inputs. Intervene only in the decoder fit.
        torch.backends.mkldnn.enabled = enabled
        try:
            for mode in MODES:
                r = write(mode, net, arch, z, folder, name, verify=True)
                records[backend+"_"+mode] = r
                print(backend, mode, r["hash"], flush=True)
        finally:
            torch.backends.mkldnn.enabled = True
    changes = {}
    for mode in MODES:
        f = [np.frombuffer((dest/b/(mode+".bin")).read_bytes(), dtype=np.uint8)
             for b in ("normal", "fallback")]
        changes[mode] = int((f[0][64:] != f[1][64:]).sum())
    return dict(records=records, changed_payload_bytes=changes,
                encoding=hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest())


@torch.inference_mode()
def main(models, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.backends.mkldnn.enabled
    name = "taef1"
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    dest.mkdir(exist_ok=True)
    records = refit(arch, models, dest, net, name)
    lib = configure("packet")
    lib.quantize_input.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
    lib.quantize_input.restype = ctypes.c_float
    plans = {"fp32":net.decoder.to(memory_format=torch.channels_last)}
    for cohort, load in (("third", third_shard),
                         ("fourth", lambda: fetch_columns(
                             URL.replace("00000.parquet", "00003.parquet"), 670837807))):
        table, info = load()
        assert table.num_rows == 250
        # The same systematic half from both archives. Never select by score.
        table = table.take(list(range(0, 250, 2)))
        if cohort == "third":
            sample = pair(table, 0)[0]
            for key, row in records["records"].items():
                backend, mode = key.split("_")
                path = dest/backend/(mode+".bin")
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row["hash"]
                plans[key], _ = prepared(path, arch, name, sample, lib, 63, True)
                plans[key].to(memory_format=torch.channels_last)
            for plan in plans.values():
                for _ in range(3):
                    plan(sample)
        info["samples"], scores = compare(table, lambda z:z, plans, complete=True)
        assert len(info["samples"]) == 125
        for key, obj in (("inputs", info), ("test", scores)):
            (dest/f"{cohort}-{key}.json").write_text(json.dumps(obj, allow_nan=False)+"\n")
        print(cohort, "finished", flush=True)
    (dest/"records.json").write_text(json.dumps(records, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
