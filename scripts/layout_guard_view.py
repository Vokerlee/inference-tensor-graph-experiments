"""Show the unavoidable cost of serving a request after earlier commitments."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from layout_advice_test import ROOT
from layout_branches import profiles


TEST = """
<script>
const check = ok => {if(!ok) throw new Error("failed dispatch demonstration")};
for(let i=0;i<profiles.length;++i) {
    select(i);
    const queue=[[0,[]]], seen=new Set([0]);
    for (const [s,path] of queue) {
        for(let m=0;m<8;++m) {
            const [k,f] = step(s,m);
            const {gap,best}=explain(path,m);
            check(Number.isFinite(gap) && gap>=0 && (gap===0)===(k!==255));
            if(k===255)continue;
            const next=path.concat(m);
            check(measure(next,next.length)===best);
            if(f!==255 && !seen.has(f)) {
                seen.add(f);
                queue.push([f,next]);
            }
        }
    }
    check(16*queue.length===bytes.length);
    check(el("find").disabled===!el("issue").disabled);
    el("clear").click();
    el("choices").children[7].click();
    el("issue").click();
    check(word.length===1 && word[0]===7);
    el("back").click();
    check(!word.length);
    el("zero").click();
    check(word.length===12 && measure(word,0)===measure(word,12));
    check(document.documentElement.scrollWidth<=window.innerWidth);
}
document.body.dataset.tested=profiles.length;
</script>
"""


def build(path, check):
    records = json.loads((ROOT/"recovery"/"guard.json").read_bytes())["profiles"]
    base, extra = profiles()
    games = base | extra
    keys = sorted(games, key=lambda x: x != "axis-2-0")
    data = []
    for name in keys:
        layers, end, start = games[name]
        assert start == 0
        row = records[name]
        data.append(dict(name=name, layers=layers, final=end, words=row["words"],
                         packed=row["packed"]))
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("@@DATA@@") == 1
    page = template.replace("@@DATA@@", json.dumps(data, separators=(",", ":")))
    path.write_text(page)
    if not check:
        return
    with TemporaryDirectory() as work:
        audit = Path(work)/"test.html"
        audit.write_text(page.replace("</body>", TEST+"</body>"))
        for size in ("1200,1150", "390,1800"):
            cmd = ["google-chrome", "--headless", "--no-first-run", "--disable-gpu",
                   "--window-size="+size, "--user-data-dir="+work+"/chrome"]
            run = subprocess.run([*cmd, "--dump-dom", audit.as_uri()], check=True,
                                 text=True, stdout=subprocess.PIPE, timeout=60)
            assert '<body data-tested="20">' in run.stdout
            capture = path.parent/("guard-"+size.split(",")[0]+".png")
            subprocess.run([*cmd, "--screenshot="+str(capture), path.as_uri()],
                           check=True, timeout=40)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), "--check" in sys.argv)
