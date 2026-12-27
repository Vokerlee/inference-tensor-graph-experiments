"""Evaluate the live-range policy and two controls after the same scheduling cut."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from pbqp_codegen import PATTERN
from pbqp_registers import TARGET, benchmark, prepare_kernel, run
from pbqp_repair import options, ratios
from pbqp_row_order import rectangle
from pbqp_schedule import compile_variant


def compile_mir(work, llc, driver, source, key, allocator):
    flags = ["-start-after=machine-scheduler"]
    record = compile_variant(work, llc, driver, source, "haswell", key, flags, allocator)
    if allocator == "greedy":
        return record
    capture = work / key
    capture.mkdir()
    proc = subprocess.run([*options(llc, "pbqp"), *flags, "-pbqp-report",
                           "-verify-machineinstrs", source,
                           "-o", "checked.s"], cwd=capture, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    traces = [s for s in proc.stderr.splitlines() if s.startswith("PBQP-ROUND ")]
    assert traces
    assert (capture/"checked.s").read_bytes() == (work/f"{key}.s").read_bytes()
    record["spilled"] = [s.split(" after")[1].split().count("0") for s in traces]
    return record


def main(llc):
    root = Path("xnnpack").resolve()
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    dest = Path("out")
    dest.mkdir(exist_ok=True)
    records = {}
    for path in sorted((root / "src/f32-gemm/gen").glob("*.c")):
        m = PATTERN.fullmatch(path.name)
        if not m or m[3] != "fma3":
            continue
        rows, cols = int(m[1]), int(m[2])
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        driver, ir = prepare_kernel(path, root, work, rows, cols, "fma3", "haswell")
        mir = work / "original.mir"
        run(*options(llc, "pbqp"), "-verify-machineinstrs", "-stop-after=machine-scheduler",
            ir, "-o", mir, cwd=work)
        change = rectangle(mir.read_text(), rows, cols//8)
        if change is None:
            records[path.name] = {"selected": "unmatched"}
            continue
        result = change["variants"]
        specs = {}
        for mode, code in result.items():
            source = work / f"{mode}.mir"
            source.write_text(code)
            for alloc in ("pbqp", "greedy"):
                key = mode+"_"+alloc
                specs[key] = compile_mir(work, llc, driver, source, key, alloc)
        for alloc in ("pbqp", "greedy"):
            specs["direct_"+alloc] = compile_variant(work, llc, driver, ir, "haswell",
                                                      "direct_"+alloc, [], alloc)
        timings = {}
        for length in (32, 128, 512):
            trial = {k: {} for k in specs}
            calls = 1000 if length <= 128 else 250
            benchmark(work, rows, cols, trial, tuple(specs), 41, k=length, calls=calls)
            for k in trial:
                for base in ("native_pbqp", "native_greedy", "direct_pbqp", "direct_greedy"):
                    trial[k][base] = ratios(trial, base, k)
            timings[length] = dict(calls=calls, trial=trial)
        print(path.name, change["pressure"], change["selected"], flush=True)
        records[path.name] = dict(pressure=change["pressure"], selected=change["selected"],
                                  mir=hashlib.sha256(mir.read_bytes()).hexdigest(),
                                  results=specs, timings=timings)
    assert len(records) == 13 and any(r["selected"] == "row" for r in records.values())
    result = dict(host=run("lscpu"), backend=run(llc, "--version"), records=records)
    (dest / "row.json").write_text(json.dumps(result)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", required=True, type=Path)
    args = parser.parse_args()
    main(args.llc.resolve())
