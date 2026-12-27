"""Separate changes in captured inputs from numerical changes inside the row solver."""

import hashlib
import json
from pathlib import Path
import sys

import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_quartet import make_plan, search
from pbqp_quartet_quality import evaluate


@torch.inference_mode()
def main(models, root, images, dest):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = TAESD(str(models/"taesd3_encoder.pth"), str(models/"taesd3_decoder.pth")).eval()
    baseline = json.loads((root/"2026-12-27-pbqp-quartet/taesd3/hybrid_6.json").read_text())
    plans = {}
    audit = {}
    for backend, enabled in (("default", True), ("plain", False)):
        torch.backends.mkldnn.enabled = enabled
        latent = net.encoder(inputs(models, CALIBRATION))
        log = []
        for build in ("native", "strict"):
            def checked(program, *args):
                code, row = search(program, *args)
                if build == "native":
                    compare, meta = search(Path("strict").resolve(), *args)
                    assert row["input_sha256"] == meta["input_sha256"]
                    log.append(int((code != compare).sum()))
                return code, row

            key = backend+"_"+build
            model, rows = make_plan(Path(build).resolve(), net.decoder, latent, Block,
                                    "hybrid", 6, dest/(key+".bin"), solver=checked)
            plans[key] = model
            audit[key] = dict(
                layers=rows,
                input_matches=sum(a["input_sha256"] == b["input_sha256"]
                                  for a, b in zip(rows, baseline, strict=True)),
                code_matches=sum(a["sha256"] == b["sha256"]
                                 for a, b in zip(rows, baseline, strict=True)),
                changed_ints_same_input=log if build == "native" else None,
            )
    # Every plan is evaluated with the same backend and the same test images.
    torch.backends.mkldnn.enabled = True
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    for domain in ("dense", "sparse"):
        latent = net.encoder(inputs(models, CALIBRATION))
        plans[domain], rows = make_plan(Path("strict").resolve(), net.decoder, latent, Block,
                                         domain, 6, dest/(domain+".bin"))
        audit[domain] = dict(layers=rows)
    evaluate(net, plans, images, dest, files)
    (dest/"audit.json").write_text(json.dumps(audit)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
