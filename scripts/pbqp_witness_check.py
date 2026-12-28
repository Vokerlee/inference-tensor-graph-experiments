"""Exercise the standalone filter explorer against every archived submove."""

import json
from pathlib import Path
import subprocess


def main():
    archive = Path("reports/statistics/2026-12-28-pbqp-export/radii/taef1/radii.json")
    data = json.loads(archive.read_bytes())
    original = Path("docs/pbqp-witness.html").read_text()
    payload = original.split('<script id="data" type="application/json">')[1].split('</script>')[0]
    samples = [data["samples"][k] for k in ("3", "9")]
    assert json.loads(payload) == [data["rows"][s["index"]] for s in samples]
    test = """
<script>
const samples = SAMPLES;
function check(condition) {
    if (!condition) throw new Error("failed check");
}
let verified = 0;
for (let index = 0; index < 2; index++) {
    byId(index ? "nine" : "three").click();
    const sites = item.graph.sites, table = samples[index].tables;
    check(active.size === item.radius - 1);
    byId("step").click();
    check(byId("delta").className === "minus");
    byId("clear").click();
    check(byId("delta").textContent === "0");
    byId("all").click();
    byId("grid").children[sites[0]].click();
    check(contribution(item.graph, active).delta >= 0);
    for (let mask = 0; mask < 2 ** sites.length; mask++) {
        const subset = new Set(sites.filter((_, j) => mask & (1 << j)));
        const labels = item.nearest.map((a, i) => subset.has(i) ? a : item.pair[i + 1]);
        let value = 0, pos = 81;
        for (let i = 0; i < 9; i++) {
            value += table[i * 9 + labels[i]];
            for (let j = i + 1; j < 9; j++) {
                value += table[pos + labels[i] * 9 + labels[j]];
                pos += 81;
            }
        }
        check(value - item.pair[0] === contribution(item.graph, subset).delta);
        check((value < item.pair[0]) === (subset.size === sites.length));
        verified++;
    }
}
check(byId("rounds").textContent === "4,095 rounds");
for (const [workers, bits] of [[4, 0], [1, 2]]) {
    byId("workers").value = workers;
    byId("bits").value = bits;
    byId("bits").dispatchEvent(new Event("change"));
    check(byId("rounds").textContent === "16 rounds");
}
document.querySelector("details").open = true;
check(document.documentElement.scrollWidth <= window.innerWidth);
document.body.dataset.verified = verified;
</script>
""".replace("SAMPLES", json.dumps(samples))
    page = Path("exercise.html")
    page.write_text(original.replace("</html>", test+"</html>"))
    for size, anchor in (("1280,1180", ""), ("390,1500", "?case=9")):
        browser = ["google-chrome", "--headless", "--disable-gpu",
                   "--no-first-run", "--window-size="+size]
        result = subprocess.run([*browser, "--dump-dom", page.resolve().as_uri()],
                                check=True, stdout=subprocess.PIPE, text=True, timeout=40)
        assert '<body data-verified="520">' in result.stdout
        target = Path("docs/pbqp-witness.html").resolve().as_uri()+anchor
        subprocess.run([*browser, "--screenshot=demo-"+size.split(",")[0]+".png", target],
                       check=True, timeout=40)


if __name__ == "__main__":
    main()
