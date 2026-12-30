"""Print the peak, observed norm and decision comparisons from the archive."""

import json
from math import sqrt
from pathlib import Path


def nrmse(metric):
    return sqrt(sum(metric["squared_error"]) / sum(metric["squared_reference"]))


def changes(first, second):
    return sum(a != b for a, b in zip(first, second, strict=True))


def main():
    report = json.loads(Path(__file__).with_name("value-delivery.json").read_text())
    blocks = report["certificate"]["blocks"]
    for index, (block, sample) in enumerate(zip(blocks, report["observations"], strict=True)):
        print(f"Block {index} | box V%, box P%, norm V%, norm P%, logits%, flips vs dense, vs original")
        traces = sample["traces"]
        for name, result in block["bounds"].items():
            row = traces[name]
            scores = [result[key] / block["normalizers"][key] for key in ("value", "projected")]
            scores.extend(nrmse(row[key]) for key in ("code_value", "projected", "logits"))
            flips = changes(row["top1"], traces["dense"]["top1"])
            before = changes(row["top1"], report["original_top1"])
            print(name, *(f"{100 * score:.4f}" for score in scores), flips, before)
        for key in ("value", "projected"):
            floor = block["common"][key]["independent_head_floor"]
            print(key, "independent-head floor %", 100 * floor / block["normalizers"][key])
        correction = block["adverse_refinement"]
        print("adverse coefficient share %", 100 * correction["reader_head_input"] / correction["total"])


if __name__ == "__main__":
    main()
