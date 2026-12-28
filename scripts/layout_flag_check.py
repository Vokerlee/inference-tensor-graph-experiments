"""Audit the standalone example against the physical profile and the two replayed words."""

import json
from pathlib import Path
import subprocess

from layout_lookahead import offline, transitions


def reference():
    base = Path("reports/statistics")
    source = base/"2026-12-28-layout-lookahead/replay/axis-1-1.json"
    replay = base/"2026-12-28-layout-dispatch/advance/execution/axis-1-1.json"
    prices = json.loads(source.read_bytes())
    routes = json.loads(replay.read_bytes())["routes"]
    rows, final = prices["rows"], prices["final_ns"]
    layers, end, start, *_ = transitions("axis", rows, final)
    expected = []
    for side in ("right", "left"):
        record = routes[side]
        options = []
        for f in (0, 1):
            # Remove the other layout from the fourth transition only.
            graph = layers.copy()
            graph[3] = [[tuple(t for t in edges if t[1] == f) for edges in row]
                        for row in layers[3]]
            value, kernels = offline(graph, end, start, record["word"])
            options.append(dict(cost=value, path=kernels))
        winner = min(options, key=lambda x: x["cost"])
        assert winner["cost"] == record["price_ns"] and winner["path"] == record["emitted"]
        assert options[0]["cost"] != options[1]["cost"]
        expected.append(options)
    print("Constrained alternatives", expected)
    return dict(rows=rows, final=final), expected


def main():
    prices, expected = reference()
    path = Path("docs/layout-flag.html")
    document = path.read_text()
    raw = document.split('<script id="data" type="application/json">')[1].split('</script>')[0]
    assert json.loads(raw) == prices
    test = """
<script>
const expected = EXPECTED;
function check(value) {
    if (!value) throw new Error("failed check");
}
check(document.documentElement.scrollWidth <= window.innerWidth);
for (let pick=0; pick<2; ++pick) {
    get("choice").children[pick].click();
    for (let b=-1; b<2; ++b) {
        get("reply").children[b+1].click();
        check(exit===pick && bit===b);
        check(document.documentElement.scrollWidth <= window.innerWidth);
        check(get("costs").rows.length===(b<0 ? 2 : 1));
        for (const future of (b<0 ? [0,1] : [b])) {
            const row=get("costs").rows[b<0 ? future : 0];
            const costs=expected[future].map(s=>s.cost);
            check(choices[future][pick].cost===costs[pick]);
            check(choices[future][pick].path.join()===expected[future][pick].path.join());
            check(row.lastElementChild.textContent===fmt.format(costs[pick]-Math.min(...costs)));
        }
    }
}
document.body.dataset.verified = "six";
</script>
""".replace("EXPECTED", json.dumps(expected))
    test_path = Path("test-flag.html")
    test_path.write_text(document.replace("</body>", test+"</body>"))
    for size in ("1140,1010", "390,1380"):
        cmd = ["google-chrome", "--headless", "--no-first-run", "--disable-gpu",
               "--window-size="+size]
        result = subprocess.run([*cmd, "--dump-dom", test_path.resolve().as_uri()],
                                check=True, stdout=subprocess.PIPE, text=True, timeout=40)
        assert '<body data-verified="six">' in result.stdout, size
        subprocess.run([*cmd, "--screenshot=flag-"+size.split(",")[0]+".png",
                        path.resolve().as_uri()], check=True, timeout=40)


if __name__ == "__main__":
    main()
