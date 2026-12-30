"""Print paired error norms for the archived query corrections."""

import json
from pathlib import Path
from sys import argv


def changes(a, b):
    return sum(i != j for i, j in zip(a, b, strict=True))


def relative_norm(metric):
    return (sum(metric["squared_error"]) / sum(metric["squared_reference"]))**0.5


def main():
    report = json.loads(Path(argv[1]).read_text())
    for i, block in enumerate(report["blocks"]):
        audit = block["audit"]
        share = sum(audit["removable"]) / sum(audit["squared_error"])
        print(f"block {i} removable {share:.8%} shift error {audit['relative_shift_difference']:.3g}")
        print("route, attention %, logits %, changes vs dense, vs original")
        traces = block["traces"]
        for name, trace in traces.items():
            row = (100 * relative_norm(trace[key]) for key in ("attention", "logits"))
            flips = changes(trace["top1"], traces["dense"]["top1"])
            before = changes(trace["top1"], report["original_top1"])
            print(name, *(f"{v:.4f}" for v in row), flips, before)


if __name__ == "__main__":
    main()
