"""Preserve the two graph studies at the source revision cited by the papers."""

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


HERE = Path(__file__).resolve().parent
REVISION = "e9eba2d583ccaa82d45fa530940be881c5edb778"
REPORTS = "reports/statistics/"
PATHS = [
    "LICENSE", ".gitmodules", "requirements*.txt", "data/pbqp-*",
    "docs/layout-*", "docs/pbqp-*", "docs/verification-archives.md",
    "scripts/layout_*", "scripts/pbqp_*", "scripts/review_*",
    ".github/workflows/layout-*", ".github/workflows/pavt-*",
    ".github/workflows/pbqp-*", ".github/workflows/review-archives.yml",
    REPORTS + "2026-12-27-pbqp-*", REPORTS + "2026-12-28-pbqp-*",
    REPORTS + "2026-12-28-layout-*",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parent).decode().strip()


def inventory():
    tree = git("ls-tree", "-r", "--name-only", REVISION)
    files = [p for p in tree.splitlines() if any(fnmatchcase(p, pat) for pat in PATHS)]
    reports = [name for name in files if name.startswith(REPORTS)]
    roots = {name.split("/")[2] for name in reports}
    guide = HERE.parent / "reports/guide/graph-studies.md"
    text = guide.read_text()
    for root in sorted(roots):
        path = f"statistics/{root}/README.md"
        if "reports/" + path not in files or text.count(f"](../{path})") != 1:
            raise ValueError(f"Missing or duplicate study entry: {root}")
    counts = (len(roots), len(reports), sum(p.startswith(".github/") for p in files))
    if counts != (66, 1238, 209):
        raise ValueError(f"Unexpected study, record and workflow counts: {counts}")
    print(f"{REVISION}: {counts} in {len(files)} source files", flush=True)
    return set(files), guide


def pack(output):
    files, guide = inventory()
    engine = git("rev-parse", REVISION + ":deps/tensor-inference-engine")
    hashes = {}
    with zipfile.ZipFile(output, "x") as archive:
        def add(key, data):
            archive.writestr(zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED)
            hashes[key] = hashlib.sha256(data).hexdigest()

        # Read only selected blobs, even in a sparse clone. Keep the two
        # recovery files distinct from the original experiment revision.
        with subprocess.Popen(["git", "cat-file", "--batch"], cwd=HERE.parent,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
            for path in sorted(files):
                reader.stdin.write(f"{REVISION}:{path}\n".encode())
                reader.stdin.flush()
                header = reader.stdout.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise ValueError(f"Cannot read pinned blob: {path}")
                size = int(header[2])
                data = reader.stdout.read(size)
                if len(data) != size or reader.stdout.read(1) != b"\n":
                    raise ValueError(f"Truncated input: {path}")
                add(path, data)
            reader.stdin.close()
            if reader.wait():
                raise RuntimeError("git cat-file failed")
        for path in (guide, Path(__file__)):
            add(path.resolve().relative_to(HERE.parent).as_posix(), path.read_bytes())
        manifest = dict(revision=REVISION, engine=engine, sha256=hashes)
        archive.writestr(zipfile.ZipInfo("study-manifest.json"),
                         json.dumps(manifest, indent=2) + "\n")
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())


def restore(replay):
    root = HERE.parent
    manifest = json.loads((root / "study-manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Wrong source revision")
    for path, digest in manifest["sha256"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file: {path}")
    print(f"Verified {len(manifest['sha256'])} files", flush=True)
    if replay:
        if not __debug__:
            raise ValueError("Enable Python assertions")
        sys.path.insert(0, str(HERE))
        from review_archives import LAYOUT, PBQP, write_kit

        output = root / "rebuilt"
        output.mkdir()
        for name, kit in (("layout", LAYOUT), ("pbqp", PBQP)):
            write_kit(name, kit, output, REVISION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true", help="check the Git snapshot and guide")
    mode.add_argument("--pack", type=Path, help="create a new source ZIP from Git")
    mode.add_argument("--verify", action="store_true", help="check every extracted file")
    mode.add_argument("--replay", action="store_true", help="verify and rebuild both review kits")
    args = parser.parse_args()
    if args.inventory:
        inventory()
    elif args.pack:
        pack(args.pack)
    else:
        restore(args.replay)
