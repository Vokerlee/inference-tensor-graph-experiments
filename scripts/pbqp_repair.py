"""Replay in-compiler PBQP spill repair on every XNNPACK FMA3 broadcast shape."""

import argparse
import hashlib
import json
import random
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

from pbqp_registers import MATCH, TARGET, benchmark, compile_kernel, run
from pbqp_trace import inspect

MOVES = (1, 2, 8)
METHODS = ["greedy", "pbqp"] + [f"repair{cap}" for cap in MOVES]
ROUNDS = 31


def options(llc, key, cpu='haswell'):
    result = [llc, "-O3", f"-mcpu={cpu}", "-relocation-model=pic",
              "-regalloc=" + ("greedy" if key == "greedy" else "pbqp"),
              "-enable-new-pm=false"]
    if key.startswith("repair"):
        result.append("-pbqp-repair=" + key[6:])
    if key in ("chain", "both"):
        result.append("-pbqp-chains")
    if key in ("star", "both"):
        result.append("-pbqp-stars")
    return result


def trace_case(work, llc, key, cpu='haswell'):
    capture = work / key
    capture.mkdir()
    source = work / "kernel.ll"
    # Keep copies of both the traced assembly and the uninstrumented object.
    (capture / "kernel.ll").symlink_to(source)
    out = capture / "code.s"
    args = options(llc, key, cpu)
    trace = subprocess.run([*args, "-verify-machineinstrs", "-pbqp-dump-graphs", "-pbqp-report",
                            "kernel.ll", "-o", out], cwd=capture, text=True, capture_output=True)
    if trace.returncode:
        raise RuntimeError(trace.stderr[-2000:])
    lines = [line for line in trace.stderr.splitlines() if line.startswith("PBQP-ROUND ")]
    graphs = sorted(capture.glob("*.pbqpgraph"), key=lambda f: int(f.name.split(".")[-2]))
    assert len(lines) == len(graphs) > 0
    reports = [inspect(g, line, allow_exchanges=key in ("chain", "star", "both"))
               for g, line in zip(graphs, lines, strict=True)]
    assert [r["round"] for r in reports] == list(range(len(lines)))
    regular = work / (key + ".s")
    obj = work / (key + ".o")
    run(*args, "-verify-machineinstrs", source, "-o", regular, cwd=work)
    assert regular.read_bytes() == out.read_bytes()
    run(*args, "-verify-machineinstrs", "-filetype=obj", source, "-o", obj, cwd=work)
    run("clang-18", "-O3", "-shared", "-fPIC", work / "driver.c", obj, "-o", work / (key + ".so"))
    code = regular.read_text()
    return dict(graphs=reports, spill_sites=len(re.findall(r"\b(?:Folded )?Spill\b", code)),
                reload_sites=len(re.findall(r"\b(?:Folded )?Reload\b", code)),
                asm=hashlib.sha256(regular.read_bytes()).hexdigest())


def compiler_time(work, llc, record, methods=METHODS, cpu='haswell'):
    """Include process launch and code generation. Omit I/O-heavy traces."""
    rng = random.Random(3329)
    commands = {key: [*options(llc, key, cpu), "-filetype=obj", work / "kernel.ll", "-o", "/dev/null"]
                for key in methods}
    order = list(commands)
    for key in order:
        record[key]["compile_ns"] = []
    for r in range(11):
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            subprocess.run(commands[key], cwd=work, check=True)
            duration = time.perf_counter_ns() - start
            if r:
                record[key]["compile_ns"].append(duration)


def ratios(data, ref, key):
    a = np.array(data[ref]["times_ns"])
    b = np.array(data[key]["times_ns"])
    paired = a/b
    rng = np.random.default_rng(2027)
    resampled = np.median(rng.choice(paired, (5000, len(paired))), axis=1)
    return [float(np.median(paired)), *np.quantile(resampled, [.025, .975])]


def summarize(records):
    summary = {}
    for key in METHODS:
        cases = list(records.values())
        method = [r[key] for r in cases]
        changed = [r for r in cases if r[key]["asm"] != r["pbqp"]["asm"]]
        summary[key] = dict(
            changed=len(changed),
            compile_median_sum_ns=sum(statistics.median(r["compile_ns"]) for r in method),
            kernel_median_sum_ns=sum(r["median_ns"] for r in method),
            saved_ns=sum(max(0, r["pbqp"]["median_ns"]-r[key]["median_ns"]) for r in changed),
            lost_ns=sum(max(0, r[key]["median_ns"]-r["pbqp"]["median_ns"]) for r in changed),
        )
        if key == "greedy":
            continue
        graphs = [g for r in method for g in r["graphs"]]
        summary[key].update(
            rounds=len(graphs),
            graph_totals={field: sum(g[field] for g in graphs)
                          for field in ("n", "edges", "cells", "pooled", "core", "matrices",
                                        "tried", "accepted", "moved")},
            peel=np.sum([g["peel"] for g in graphs], axis=0).tolist(),
            initial=np.sum([g["initial"] for g in graphs], axis=0).tolist(),
            spilled=np.sum([g["blockers"]["spilled"] for g in graphs], axis=0).tolist(),
            allocated=np.sum([g["blockers"]["allocated"] for g in graphs], axis=0).tolist(),
            saved=sum(g["original"] - g["repaired"] for g in graphs),
        )
    return summary


def main(llc):
    root = Path("xnnpack").resolve()
    assert run("git", "rev-parse", "HEAD", cwd=root).strip() == TARGET
    records = {}
    for path in sorted((root / "src/f32-gemm/gen").glob("*.c")):
        if not (match := MATCH.fullmatch(path.name)):
            continue
        m, n = map(int, match.groups())
        work = Path("work", path.stem).resolve()
        work.mkdir(parents=True)
        record = compile_kernel(path, root, work, llc, True, m, n)
        baseline = record["pbqp"]["asm"]
        del record["graphs"]
        for key in METHODS[1:]:
            record[key] = trace_case(work, llc, key)
            assert record[key]["graphs"][0]["hash"] == record["pbqp"]["graphs"][0]["hash"]
            assert record[key]["graphs"][0]["before"] == record["pbqp"]["graphs"][0]["before"]
            if not any(r["accepted"] for r in record[key]["graphs"]):
                assert record[key]["asm"] == baseline
        benchmark(work, m, n, record, METHODS, ROUNDS)
        compiler_time(work, llc, record)
        for key in METHODS:
            record[key]["paired_vs_pbqp"] = ratios(record, "pbqp", key)
        records[path.name] = record
    assert len(records) == 13
    out = Path("out")
    out.mkdir(exist_ok=True)
    results = dict(host=run("lscpu"), source=TARGET, compiler=run("clang-18", "--version"),
                   backend=run(llc, "--version"), kernels=records)
    (out / "registers.json").write_text(json.dumps(results) + "\n")
    (out / "summary.json").write_text(json.dumps(summarize(records), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llc", required=True, type=Path)
    main(parser.parse_args().llc.resolve())
