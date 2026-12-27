"""Separate full-graph opportunity, sufficient service bounds and exact checks."""

from collections import Counter
import json
from pathlib import Path

from grouped_service import Group, K, N, divide, gate_margin, ordinary, spatial_costs, transpose
from native_packet_check import audit
from sd15_graph import graph


def count(ops, rules):
    totals = Counter()
    families = {}
    for op in ops:
        families.setdefault(op.family, Counter()).update(
            sites=1, macs=op.macs(), issues=ordinary(op))
        totals.update(macs=op.macs(), padded=ordinary(op))
        _, wide, digits = spatial_costs(op)
        totals.update(wide_spatial=wide, byte_spatial=digits)
        if op.family in ("scores", "values"):
            totals["attention_dense_bound"] += divide(op.macs(), K * N)
        else:
            totals["attention_dense_bound"] += ordinary(op)
        if op.family == "text":
            totals["cached_text"] += ordinary(op)
        oriented = min(ordinary(op), transpose(op))
        totals["either_order"] += oriented
        if op.family in ("scores", "values"):
            totals[op.family + "_either"] += oriented
            totals[op.family + "_returns"] += divide(
                op.copies * op.rows * op.outputs, N)
        group = Group.for_inner(op.inner)
        if op.family != "point" or not group or op.rows % group.size:
            continue
        key = f"{op.rows}x{op.inner}x{op.outputs}"
        if key not in rules:
            rules[key] = dict(padded=ordinary(op), **group.cost(op), sites=[])
        record = rules[key]
        record["sites"].append(op.site)
        record.update(gate_margin(op, record))
        totals["gain_oriented"] += max(0, oriented - record["serial"])
        totals["gain_oriented_sites"] += int(oriented > record["serial"])
        if oriented > record["serial"]:
            totals["exposed_oriented"] += oriented
            totals["exposed_drain"] += record["drain"]
        for setting in ("compute", "serial", "overlap"):
            gain = max(0, ordinary(op) - record[setting])
            totals[f"saved_{setting}"] += gain
            totals[f"sites_{setting}"] += int(gain > 0)
        if record["serial"] < ordinary(op):
            totals.update(winning_macs=op.macs(), winning_padded=ordinary(op),
                          winning_output_drain=divide(op.rows * op.outputs * 4, K))
    savings = totals["saved_serial"]
    percents = {k: round(100 * savings / totals[k], 4)
                for k in ("padded", "wide_spatial", "byte_spatial",
                          "attention_dense_bound", "winning_padded")}
    percents["cached"] = round(100 * savings / (totals["padded"] - totals["cached_text"]), 4)
    for t, d in (("saved_compute", "padded"), ("saved_overlap", "padded"),
                 ("gain_oriented", "either_order")):
        percents[t] = round(100 * totals[t] / totals[d], 4)
    percents["scores_and_values"] = round(100 * (families["scores"]["issues"]
                                          + families["values"]["issues"]) / totals["padded"], 4)
    return dict(totals=totals, percentages=percents, families=families)


def main():
    ops, provenance = graph()
    groups = sorted({op.inner for op in ops if op.family == "point"
                     and Group.for_inner(op.inner)})
    checks = {inner: audit(Group.for_inner(inner)) for inner in groups}
    rules = {}
    ledger = count(ops, rules)
    summary = dict(source=provenance, **ledger, exact_checks=checks, schedules=rules)
    Path("sd15-grouped.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
