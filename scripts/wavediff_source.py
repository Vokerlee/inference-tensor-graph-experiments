"""Read the pinned inference commands as data, without importing upstream code."""

import argparse
import hashlib
import shlex
import urllib.request
from pathlib import Path


REVISION = "f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e"
DIGESTS = {
    "run.sh": "3196d61d40159272e792da4390a820e5b4852bee64c113605946cd3e1b80e71f",
    "test_wddgan.py": "2e7fc027e2f823291124cb7043ed226450d7345858dec2ad7d8b5f5eb30065ae",
    "score_sde/models/layerspp.py":
        "72955a4b397a0f5a1cc56d4feea49c8bb24971bc17c26415eb1ec96752ba4a4d",
    "score_sde/models/ncsnpp_generator_adagn.py":
        "f79cc7b8981c6cda9c37edb99b62375a3ff1f2a9d841c7aae8634ad7de9f1a57",
}


def source(path, directory):
    if directory:
        data = (Path(directory) / path).read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/VinAIResearch/WaveDiff/{REVISION}/{path}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGESTS[path]:
        raise ValueError(f"Unexpected source digest for {path}")
    return data.decode()


def configurations(directory=None):
    files = {path: source(path, directory) for path in DIGESTS}
    # Defaults in test_wddgan.py, pinned together with the graph and its constructor.
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("image_size", "current_resolution", "num_channels_dae", "num_res_blocks"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ch_mult", nargs="+", required=True, type=int)
    parser.add_argument("--patch_size", type=int, default=1)
    parser.add_argument("--net_type", default="normal")
    parser.add_argument("--no_use_freq", action="store_true")
    parser.add_argument("--resblock_type", default="biggan")
    parser.add_argument("--progressive_input", default="residual")
    for line in files["run.sh"].replace("\\\n", " ").splitlines():
        if line.strip().startswith("python test_wddgan.py "):
            args, _ = parser.parse_known_args(shlex.split(line, comments=True)[2:])
            if args.net_type == "wavelet" and not args.no_use_freq:
                assert args.progressive_input == "residual" and args.resblock_type == "biggan"
                yield args


def geometry(args):
    """Count the ordinary hs stack and the separate skipHs stack at the last push."""
    assert args.current_resolution % args.patch_size == 0
    side = args.current_resolution // args.patch_size
    ordinary = [side**2 * args.num_channels_dae]
    levels = []
    for index, multiplier in enumerate(args.ch_mult):
        width = args.num_channels_dae * multiplier
        ordinary.extend([side**2 * width] * args.num_res_blocks)
        if index + 1 == len(args.ch_mult):
            break
        assert side % 2 == 0 and width % 64 == 0
        side //= 2
        ordinary.append(side**2 * width)
        levels.append((side, width))
    return levels, ordinary
