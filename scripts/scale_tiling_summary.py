"""Print the frozen rank, mask and downstream decisions."""

import json
from pathlib import Path
import sys


def main(path):
    report = json.loads(Path(path).read_text())
    print(report["prime"], report["scalar_check"])
    pairings = ["01-23", "02-13", "03-12"]
    columns = ["global", *pairings, "shift", "separate", "reference"]
    for i, record in enumerate(report["blocks"]):
        cond = record["conditions"]
        windows = sum(bool(pairs) for pairs in cond["by_window"])
        print(i, "det", record["determinant"], "pairs", len(cond["pairs"]), "windows", windows)
        print(cond["histogram"])
        print("metric", *columns)
        for key in ("input", "value", "projected", "logits", "vs_original_projected", "vs_original_logits"):
            values = {
                name: sum(record["traces"][name][key]["squared_error"]) for name in columns
            }
            print(key, *(f"{v:.7g}" for v in values.values()))
            if key in {"projected", "logits"}:
                best = min(pairings, key=values.get)
                print("shift ratios", "global", values["shift"] / values["global"],
                      best, values["shift"] / values[best])


if __name__ == "__main__":
    main(sys.argv[1])
