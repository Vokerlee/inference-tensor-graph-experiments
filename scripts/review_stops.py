"""Build the standalone stopping-time view from the archived count tables."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
RACES = ROOT / "reports/statistics/2026-12-28-pbqp-geometry/races"


def document():
    template = (ROOT / "scripts/review_stops.html").read_text()
    lanes = json.loads((RACES / "cutoffs/eviction.json").read_bytes())["lanes"]
    spans = sorted(span for lane in lanes for span in lane)
    orders = sorted({entry[2] for entry in spans})
    traces = [[[a, b, r] for a, b, k, r in spans if k == j] for j in orders]
    rows = []
    for model in ("taef1", "taesd3"):
        data = json.loads((RACES / model / "races.json").read_bytes())
        for layer in data["current"]:
            for index, vol in enumerate(layer["volume"]):
                work = [col[index] for col in layer["counts"]]
                rows.append([vol, 2*min(work), *(work[j] for j in orders)])
    assert len(rows) == 4224 and template.count("@@DATA@@") == 1
    data = json.dumps(dict(rows=rows, orders=orders, traces=traces), separators=(",", ":"))
    return template.replace("@@DATA@@", data)


def browser_check(output):
    expected = json.loads((RACES / "cutoffs/stops.json").read_bytes())["original"]
    test = """
<script>
const expected = EXPECTED;
function check(flag) {
    if (!flag) throw new Error("replay disagrees with archive");
}
check(selected===1022 && rows.length===4224);
check(finishes[0][1022]===expected.reset_at_worst && finishes[3][1022]===expected.saved_at_worst);
check(finishes[0].every((t,i)=>t<=rows[i][1]));
check(rows.filter((r,i)=>progress(r,0,finishes[0][i]).repeated>0).length===expected.paying);
for(const [m,record] of [[1,expected.single["3"]],[2,expected.single["14"]]]) {
    byId("options").children[m].click();
    check(values[m].join() === [record.earlier,record.total,record.worst].join());
    check(gains[m][selected] === record.worst);
    byId("next").click();
    check(gains[m][selected]>0);
}
check(values[3].join()===[expected.delayed,expected.total_delay,expected.worst_delay].join());
check(gains[3].every((t,j)=>t===Math.max(gains[1][j],gains[2][j])));
byId("hidden").click();
check(gains[3][selected]===0 && progress(rows[selected],0,finishes[0][selected]).repeated>0);
byId("model").selectedIndex=1;
byId("index").value=481;
byId("index").dispatchEvent(new Event("change"));
check(selected===2593 && gains[3][selected]===468);
check(document.documentElement.scrollWidth <= window.innerWidth);
document.body.dataset.checked="true";
</script>
""".replace("EXPECTED", json.dumps(expected))
    with TemporaryDirectory() as work:
        path = Path(work)/"audit.html"
        path.write_text(output.read_text().replace("</body>", test+"</body>"))
        for size in ("1200,1550", "390,2000"):
            cmd = ["google-chrome", "--headless", "--no-first-run", "--disable-gpu",
                   "--window-size="+size, "--user-data-dir="+work+"/chrome"]
            run = subprocess.run([*cmd, "--dump-dom", path.as_uri()], check=True,
                                 text=True, stdout=subprocess.PIPE, timeout=40)
            assert '<body data-checked="true">' in run.stdout
            capture = output.parent/("proof-"+size.split(",")[0]+".png")
            subprocess.run([*cmd, "--screenshot="+str(capture), output.as_uri()],
                           check=True, timeout=40)


if __name__ == "__main__":
    page = Path(sys.argv[1]).resolve()
    page.write_text(document())
    if "--check" in sys.argv:
        browser_check(page)
