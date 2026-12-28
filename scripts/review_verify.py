"""Verify the bundled records with Python's standard library."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show numbered checks")
    parser.add_argument("number", nargs="?", type=int, help="run a single check")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    data = json.loads((root/"manifest.json").read_bytes())
    for name, digest in data["sha256"].items():
        if sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed file: {name}")
    checks = data["checks"]
    if args.number is not None and not 1 <= args.number <= len(checks):
        parser.error(f"Choose a number from 1 to {len(checks)}")
    for number, (title, script, *inputs) in enumerate(checks, 1):
        if args.number is not None and args.number != number:
            continue
        print(f"{number}. {title}", flush=True)
        if not args.list:
            subprocess.run([sys.executable, "-B", "-E", "-S", f"scripts/{script}.py", *inputs],
                           cwd=root, check=True)
    if not args.list:
        print("All requested checks passed.")


if __name__ == "__main__":
    main()
