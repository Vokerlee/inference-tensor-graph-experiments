"""Freeze a preview file using eight unlabeled latents. Audit 120 other images."""

from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pbqp_domain_transfer import MODES, calibration, intersections
from pbqp_flux_columns import URL, fetch_columns, pair
from pbqp_generated import compare
from pbqp_order_writer import write
from pbqp_preview import architecture, read_native
from pbqp_select_preview import rank


def compare_files(scores, winner, local):
    rng = np.random.default_rng(59123)
    index = rng.integers(0, 120, size=(20000, 120))
    selected = np.array(scores[winner]["source"])
    report = {}
    for key in (local, "photos_pairs", "latents_pairs", "latents_guided4", "latents_descent"):
        baseline = np.array(scores[key]["source"])
        gain = 1 - selected[index].sum(1)/baseline[index].sum(1)
        report[key] = dict(gain=float(1-selected.sum()/baseline.sum()),
                           interval=np.quantile(gain, [.005, .995]).tolist(),
                           wins=int(sum(selected < baseline)), losses=int(sum(selected > baseline)))
    return report


def check_split(root, samples):
    overlaps = intersections(root, samples)
    previous = json.loads((root/"2026-12-27-pbqp-domain"/"inputs.json").read_text())
    overlaps["fourth"] = {}
    for key in ("image", "latent", "id"):
        seen = {item[key] for item in previous["samples"]}
        current = {item[key] for item in samples}
        overlaps["fourth"][key] = dict(unique=len(current), intersection=len(current & seen))
    for group in overlaps.values():
        for record in group.values():
            assert record == dict(unique=128, intersection=0)
    return overlaps


@torch.inference_mode()
def main(models, root, dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    name = "taef1"
    arch = architecture(models, name)
    net = arch.TAESD(str(models/f"{name}_encoder.pth"), str(models/f"{name}_decoder.pth")).eval()
    records, paths = {}, {}
    for source, z in calibration(net, models, root).items():
        folder = dest/source
        folder.mkdir()
        for mode in MODES:
            key = source+"_"+mode
            records[key] = write(mode, net, arch, z, folder, name, verify=True)
            paths[key] = folder/(mode+".bin")
            assert sha256(paths[key].read_bytes()).hexdigest() == records[key]["hash"]
    (dest/"fits.json").write_text(json.dumps(records)+"\n")
    # Use zero-based indices 0..7 for the decision. Pass only the raw latents.
    table, info = fetch_columns(URL.replace("00000.parquet", "00004.parquet"), 671264053)
    assert table.num_rows == 250
    batch = np.asarray(table["latent"].slice(0, 8).to_pylist(), dtype=np.float16)
    assert batch.shape == (8, 16, 64, 64)
    library = Path("packet.so").resolve()
    fp32 = net.decoder.to(memory_format=torch.channels_last)
    readers = {key: read_native(path, arch, name, library) for key, path in paths.items()}
    result = rank(fp32, readers, torch.from_numpy(batch))
    winner = result["picked"]
    local = min((k for k in paths if not k.endswith("guided4")),
                key=lambda k: fsum(result["deviations"][k]))
    np.save(dest/"new.npy", batch, allow_pickle=False)
    command = [sys.executable, "-B", "scripts/pbqp_select_preview.py", "--model", name,
               "--inputs", models, "--latents", dest/"new.npy", "--native-library", library,
               *paths.values()]
    clean = json.loads(subprocess.check_output(command))
    assert clean["sha256"] == records[winner]["hash"]
    assert clean["picked"] == str(paths[winner])
    assert all(result["deviations"][k] == clean["deviations"][str(p)] for k, p in paths.items())
    result.update(best_local=local, cli=clean)
    (dest/"picked.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    print("Fixed full and local choices", winner, local, flush=True)

    # Read RGB only after both choices are fixed. Score indices 8..127.
    info["selection"] = [pair(table, i)[2] for i in range(8)]
    samples, scores = compare(table.slice(8, 120), lambda z:z, {"fp32":fp32, **readers}, complete=True)
    info["samples"] = [dict(x, index=i+8) for i, x in enumerate(samples)]
    info["overlap"] = check_split(root, info["selection"]+info["samples"])
    for key, row in (("inputs", info), ("test", scores), ("effects", compare_files(scores, winner, local))):
        (dest/(key+".json")).write_text(json.dumps(row, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
