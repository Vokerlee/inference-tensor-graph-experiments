"""Audit dot-product loops and compare stock schedules with the same PBQP pass."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

from pbqp_codegen import FAMILY, PATTERN, summarize_assembly
from pbqp_registers import TARGET, benchmark, prepare_kernel, run
from pbqp_repair import options, ratios


SCHEDULES = {"default": [], "disabled": ["-enable-misched=false"],
             "minimum": ["-misched=ilpmin"], "maximum": ["-misched=ilpmax"]}


def audit(root, dest):
    for family in FAMILY:
        folder = root / family
        recorded = json.loads((folder / "registers.json").read_text())["records"]
        hot = {}
        with tarfile.open(folder / "assembly.tar.gz") as archive:
            for name, row in recorded.items():
                hot[name] = cases = {}
                for method, variant in row["variants"].items():
                    raw = archive.extractfile(f"out/{Path(name).stem}-{method}.s").read()
                    assert hashlib.sha256(raw).hexdigest() == variant["asm"]
                    counts = summarize_assembly(raw.decode())
                    assert counts["total"] == variant["assembly"]["total"]
                    cases[method] = counts["loops"]
        (dest / f"{family}.json").write_text(json.dumps(hot)+"\n")


def compile_variant(work, llc, driver, source, cpu, key, flags, allocator='pbqp'):
    gen = [*options(llc, allocator, cpu), *flags, "-verify-machineinstrs"]
    asm, obj = work / f"{key}.s", work / f"{key}.o"
    run(*gen, source, "-o", asm, cwd=work)
    run(*gen, "-filetype=obj", source, "-o", obj, cwd=work)
    run("clang-18", "-O3", "-shared", "-fPIC", driver, obj, "-o", work / f"{key}.so")
    return dict(asm=hashlib.sha256(asm.read_bytes()).hexdigest(),
                obj=hashlib.sha256(obj.read_bytes()).hexdigest(),
                counts=summarize_assembly(asm.read_text()))


def probe(root, llc, dest):
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    records = {}
    machine = dest / "mir"
    machine.mkdir()
    flags = run(llc, "--help-hidden")
    (dest / "scheduler.txt").write_text("\n".join(
        line for line in flags.splitlines() if re.search(r"misched|ilpmin|ilpmax", line))+"\n")
    for path in sorted((root / "src/f32-gemm/gen").glob("*.c")):
        m = PATTERN.fullmatch(path.name)
        if not m or m[3] != "fma3":
            continue
        rows, cols = int(m[1]), int(m[2])
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        driver, ir = prepare_kernel(path, root, work, rows, cols, "fma3", "haswell")
        mir = machine / f"{path.stem}.mir"
        run(*options(llc, "pbqp"), "-verify-machineinstrs", "-stop-after=machine-scheduler",
            ir, "-o", mir, cwd=work)
        variants = {}
        for label, args in SCHEDULES.items():
            variants[label] = compile_variant(work, llc, driver, ir, "haswell", label, args)
        try:
            variants["resumed"] = compile_variant(work, llc, driver, mir, "haswell", "resumed",
                                                  ["-start-after=machine-scheduler"])
        except subprocess.CalledProcessError:
            print("MIR round trip unavailable", path.name, flush=True)
        benchmark(work, rows, cols, variants, tuple(variants), 31)
        for label in variants:
            variants[label]["paired_vs_default"] = ratios(variants, "default", label)
        records[path.name] = variants
        print(path.name, list(variants), flush=True)
    assert len(records) == FAMILY["fma3"][1]
    result = dict(host=run("lscpu"), backend=run(llc, "--version"), records=records)
    (dest / "schedules.json").write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", required=True, type=Path)
    args = parser.parse_args()
    output = Path("out").resolve()
    output.mkdir()
    audit(Path("previous"), output)
    probe(Path("xnnpack").resolve(), args.llc.resolve(), output)
