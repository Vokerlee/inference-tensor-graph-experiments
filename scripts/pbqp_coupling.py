"""What does the PBQP interaction contribute beyond a mixed weight alphabet?"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pbqp_decoder import CALIBRATION, inputs
from pbqp_quartet import make_plan, search
from pbqp_quartet_quality import evaluate


def independent(program, domain, steps, initial, gram, cross, passes):
    # Anchor every other quartet at its initializer. Each group now
    # sees the exact loss of changing only that group. Apply the whole
    # proposal only on rows whose actual coupled cost does not increase.
    assert domain == "hybrid" and passes == 1
    diagonal = np.zeros_like(gram)
    for i in range(0, 576, 4):
        diagonal[i:i+4, i:i+4] = gram[i:i+4, i:i+4]
    w0 = (initial.double()*steps.double()).flatten(1).numpy()
    fields = cross-w0@(gram-diagonal)
    proposal, row = search(program, domain, steps, initial, diagonal, fields, passes)
    delta = ((proposal-initial).double()*steps.double()).flatten(1).numpy()
    change = np.sum((delta@gram+2*(w0@gram-cross))*delta, axis=1)
    use = torch.from_numpy(change <= 0).view(-1, 1, 1, 1)
    row["rejected_rows"] = int((change > 0).sum())
    return torch.where(use, proposal, initial), row


def frozen(program, domain, steps, initial, gram, cross, passes):
    assert domain == "hybrid"
    z, row = search(program, "frozen", steps, initial, gram, cross, passes)
    dense = (initial.abs() <= 3).all(dim=-1)
    assert (z[dense].abs() <= 3).all()
    assert ((z[~dense] != 0).sum(dim=-1) <= 2).all()
    return z, row


def full(program, domain, steps, initial, gram, cross, passes):
    z, row = search(program, domain, steps, initial, gram, cross, passes)
    small = (initial.abs() <= 3).all(dim=-1)
    row["to_wide"] = int((small & (z.abs() > 3).any(dim=-1)).sum())
    row["to_dense"] = int((~small & ((z != 0).sum(dim=-1) > 2)).sum())
    return z, row


@torch.inference_mode()
def main(models, root, images, dest, checkpoint):
    known = json.loads((root/"2026-12-27-pbqp-sat/capture/manifest.json").read_text())
    for path in models.iterdir():
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == known[path.name]
    sys.path.insert(0, str(models.resolve()))
    from taesd import TAESD, Block

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dest.mkdir(exist_ok=True)
    net = TAESD(str(models/f"{checkpoint}_encoder.pth"),
                str(models/f"{checkpoint}_decoder.pth")).eval()
    latent = net.encoder(inputs(models, CALIBRATION))
    networks = {}
    for key, passes, solver in (("independent", 1, independent), ("single", 1, full),
                                ("fixed", 6, frozen), ("mixed", 6, full)):
        print(checkpoint, key, flush=True)
        try:
            model, rows = make_plan(Path("solve").resolve(), net.decoder, latent, Block,
                                    "hybrid", passes, dest/(key+".bin"), solver=solver)
        except ArithmeticError as error:
            if key != "independent":
                raise
            # Exclude an unverified control rather than relaxing the check.
            (dest/"failed-independent.json").write_text(json.dumps(error.args[0])+"\n")
            continue
        networks[key] = model
        (dest/(key+".json")).write_text(json.dumps(rows)+"\n")
    files = sorted(images.glob("*.jpg"))
    ids = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert ids == json.loads((root/"2026-12-27-pbqp-prune/test/test.json").read_text())
    evaluate(net, networks, images, dest, files)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
