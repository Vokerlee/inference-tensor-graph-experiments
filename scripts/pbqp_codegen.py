"""Compile and execute all pinned FMA3, AVX and AVX512F FP32 broadcast kernels."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import time

from pbqp_registers import TARGET, benchmark, prepare_kernel, run
from pbqp_repair import options, ratios
from pbqp_trace import inspect

METHODS = ("greedy", "pbqp", "chain", "star", "both")
FAMILY = {"fma3": ("haswell", 13), "avx": ("sandybridge", 10),
          "avx512f": ("skylake-avx512", 42)}
PATTERN = re.compile(r"f32-gemm-(\d+)x(\d+)-minmax-(avx|fma3|avx512f)-broadcast\.c")
ROUNDS = 31
LENGTHS = {32: 1000, 128: 1000, 512: 250}


def summarize_assembly(code):
    """Report annotated sites in the whole function and its dot-product loop."""
    def counts(text):
        return dict(spills=len(re.findall(r"\b(?:Folded )?Spill\b", text)),
                    reloads=len(re.findall(r"\b(?:Folded )?Reload\b", text)),
                    fma=len(re.findall(r"\bvfmadd\w*ps\b", text)),
                    mul=len(re.findall(r"\bvmulps\b", text)))

    loops = []
    for m in re.finditer(r"^(\.LBB\d+_\d+):[^\n]*(?:\n[ \t]*#[^\n]*)?Inner Loop Header", code, re.MULTILINE):
        tail = code[m.end():]
        target = re.search(r"^\s*j\w+\s+" + re.escape(m[1]) + r"\b", tail, re.MULTILINE)
        if target:
            detail = counts(tail[:target.end()])
            if detail["fma"] + detail["mul"]:
                loops.append(detail)
    return dict(total=counts(code), loops=loops)


def traced(args, work, key, detailed):
    folder = work / key
    folder.mkdir()
    (folder / "kernel.ll").symlink_to(work / "kernel.ll")
    flags = ["-pbqp-dump-graphs"] if detailed else []
    result = subprocess.run([*args, "-verify-machineinstrs", *flags, "-pbqp-report",
                             "kernel.ll", "-o", "code.s"], cwd=folder, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    trace = [s for s in result.stderr.splitlines() if s.startswith("PBQP-ROUND ")]
    assert trace and (folder / "code.s").read_bytes() == (work / f"{key}.s").read_bytes()
    reports = []
    for i, line in enumerate(trace):
        if detailed:
            path, = folder.glob(f"*.{i}.pbqpgraph")
            row = inspect(path, line, allow_exchanges=True)
        else:
            counters, payload = line.split(" before")
            before, after = [list(map(int, x.split())) for x in payload.split(" after")]
            names = ("round", "snapshot_ns", "solve_ns", "repair_ns", "supported",
                     "pointers", "tried", "accepted", "moved")
            row = dict(zip(names, map(int, counters.split()[1:]), strict=True))
            assert len(before) == len(after)
            assert before.count(0) >= after.count(0)
            assert sum(x != y for x, y in zip(before, after)) <= row["moved"]
            row.update(before=before, after=after)
        assert i == row["round"]
        reports.append(row)
    return reports


def compile_all(work, driver, ir, llc, cpu, detailed):
    record = {}
    for key in METHODS:
        args = options(llc, key, cpu)
        asm, obj = work / f"{key}.s", work / f"{key}.o"
        run(*args, "-verify-machineinstrs", ir, "-o", asm, cwd=work)
        run(*args, "-verify-machineinstrs", "-filetype=obj", ir, "-o", obj, cwd=work)
        run("clang-18", "-O3", "-shared", "-fPIC", driver, obj, "-o", work / f"{key}.so")
        row = dict(assembly=summarize_assembly(asm.read_text()),
                   asm=hashlib.sha256(asm.read_bytes()).hexdigest(),
                   obj=hashlib.sha256(obj.read_bytes()).hexdigest())
        if key != "greedy":
            row["graphs"] = traced(args, work, key, detailed)
            if key != "pbqp":
                ref = record["pbqp"]
                assert ref["graphs"][0]["before"] == row["graphs"][0]["before"]
                if detailed:
                    assert ref["graphs"][0]["hash"] == row["graphs"][0]["hash"]
                if not any(r["accepted"] for r in row["graphs"]):
                    assert row["asm"] == ref["asm"] and row["obj"] == ref["obj"]
        record[key] = row
    return record


def time_compilation(llc, cpu, work):
    order = list(METHODS)
    rng = random.Random(3329)
    samples = {k: [] for k in order}
    commands = {k: [*options(llc, k, cpu), "-filetype=obj", work / "kernel.ll",
                    "-o", "/dev/null"] for k in order}
    for r in range(8):
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            subprocess.run(commands[key], cwd=work, check=True)
            elapsed = time.perf_counter_ns()-start
            if r:
                samples[key].append(elapsed)
    return samples


def measure(work, m, n):
    results = {}
    for length, calls in LENGTHS.items():
        trial = {k: {} for k in METHODS}
        benchmark(work, m, n, trial, METHODS, ROUNDS, k=length, calls=calls)
        for key in METHODS:
            trial[key]["paired_vs_pbqp"] = ratios(trial, "pbqp", key)
            trial[key]["paired_vs_greedy"] = ratios(trial, "greedy", key)
        results[length] = dict(calls=calls, trial=trial)
    return results

def summary(records):
    out = {}
    for key in METHODS:
        cases = list(records.values())
        changed = [r for r in cases if r["variants"][key]["obj"] != r["variants"]["pbqp"]["obj"]]
        graphs = [g for r in cases for g in r["variants"][key].get("graphs", [])]
        info = dict(changed=len(changed), rounds=len(graphs),
                    accepted=sum(g["accepted"] for g in graphs),
                    compile_ns=sum(statistics.median(r["compile"][key]) for r in cases))
        for length in LENGTHS:
            wins, losses = [], []
            delta = []
            for name, row in records.items():
                if row not in changed or not row["timings"]:
                    continue
                sample = row["timings"][length]
                data = sample["trial"]
                delta.append((data["pbqp"]["median_ns"]-data[key]["median_ns"])/sample["calls"])
                _, low, high = data[key]["paired_vs_pbqp"]
                if low > 1:
                    wins.append(name)
                if high < 1:
                    losses.append(name)
            info[length] = dict(tested=len(delta), faster=wins, slower=losses,
                                saved=sum(max(d, 0) for d in delta),
                                lost=sum(max(-d, 0) for d in delta))
        out[key] = info
    return out


def main(llc, family):
    root = Path("xnnpack").resolve()
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    cpu, count = FAMILY[family]
    flags = set(next(s.partition(":")[2] for s in Path("/proc/cpuinfo").read_text().splitlines()
                     if s.startswith("flags")).split())
    execute = family != "avx512f" or {"avx512f", "avx512bw", "avx512vl",
                                       "avx512dq", "avx512cd"} <= flags
    out = Path("out")
    out.mkdir(exist_ok=True)
    records = {}
    for path in sorted((root / "src/f32-gemm/gen").glob("*.c")):
        m = PATTERN.fullmatch(path.name)
        if not m or m[3] != family:
            continue
        print(path.name, flush=True)
        rows, cols = int(m[1]), int(m[2])
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        driver, ir = prepare_kernel(path, root, work, rows, cols, family, cpu)
        variants = compile_all(work, driver, ir, llc, cpu, family != "avx512f")
        timings = measure(work, rows, cols) if execute else {}
        records[path.name] = dict(ir=hashlib.sha256(ir.read_bytes()).hexdigest(),
                                  variants=variants, timings=timings,
                                  compile=time_compilation(llc, cpu, work))
        for mode in METHODS:
            shutil.copyfile(work / (mode + ".s"), out / f"{path.stem}-{mode}.s")
        if family == "avx512f":
            shutil.rmtree(work)
    assert len(records) == count
    meta = dict(family=family, target=cpu, source=TARGET, executed=execute, host=run("lscpu"),
                compiler=run("clang-18", "--version"), backend=run(llc, "--version"))
    (out / "registers.json").write_text(json.dumps(dict(**meta, records=records)) + "\n")
    (out / "summary.json").write_text(json.dumps(summary(records), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", required=True, type=Path)
    parser.add_argument("--family", choices=FAMILY, required=True)
    args = parser.parse_args()
    main(args.llc.resolve(), args.family)
