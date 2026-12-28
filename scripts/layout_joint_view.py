"""Generate an offline reader for the two 37-bit ResMLP profiles."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_joint_stream import JointStream
from layout_joint_table import ROOT, compile_decoder
from layout_lookahead import transitions


def profile(name):
    source = json.loads((REPLAY/(name+".json")).read_bytes())
    tables = transitions("axis", source["rows"], source["final_ns"])
    layers, end, start, mask, options = tables
    specs = json.loads((ROOT/"joint.json").read_bytes())[name]["frontier"]
    spec = next(row for row in specs if row["extra"] == 1)
    stream = JointStream(Advice(tables[:3]), spec["widths"])
    binary, counts = compile_decoder(stream)
    targets = json.loads((ROOT/"joint-table.json").read_bytes())[name]
    record = next(row for row in targets if row["extra"] == 1)
    assert record["digest"] == sha256(binary).hexdigest()
    states = [stream.root]
    encoder = []
    for i, width in enumerate(stream.packets):
        children = {}
        layer = []
        for state in states:
            links = []
            for node, edges in stream.children(i, state):
                src = [None]*sum(node[1])
                for (p, r, value), (f, idx), kernel in edges:
                    parent = r + (state[1][0] if p else 0)
                    dest = idx + (node[1][0] if f else 0)
                    src[dest] = (parent << width) + value
                assert all(x is not None for x in src)
                links.append([children.setdefault(node, len(children)), src])
            layer.append(links)
        encoder.append(layer)
        states = list(children)
    cases = json.loads((ROOT/"execution"/(name+".json")).read_bytes())["records"]
    tests = []
    for item in cases:
        word = tuple(map(int, item["word"]))
        tests.append([word, stream.encode(word), item["emitted"], item["price_ns"]])
    return dict(binary=b64encode(binary).decode("ascii"), counts=counts, encoder=encoder,
                layers=layers, terminal=end, start=start, masks=[mask(k) for k in options]), tests


def build(path, check):
    content, examples = zip(*(profile(name) for name in ("axis-2-0", "axis-2-1")))
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("@@DATA@@") == 1
    page = template.replace("@@DATA@@", json.dumps(content, separators=(",", ":")))
    path.write_text(page)
    if not check:
        return
    test = """
<script>
const known = @@CASES@@;
function check(condition) {
    if (!condition) throw new Error("failed path check");
}
let cases = 0;
for (let t=0;t<2;t++) {
    select(t);
    for (const [input,encoded,kernels,target] of known[t]) {
        const challenge = encode(input);
        check(challenge.join()===encoded.join());
        const taken = dispatch(challenge);
        check(taken.map(x=>x.kernel).join()===kernels.join());
        check(taken.map(x=>x.mask).join()===input.join());
        check(price(taken)===target && offline(input)===target);
        ++cases;
    }
    for (let j=0;j<36;j++) {
        const button = $("controls").querySelectorAll("button")[j];
        button.click();
        check(price(dispatch(encode(word)))===offline(word));
    }
    $("example").click();
    $("advance").click();
    check(step===2 && $("results").children.length===2);
    $("whole").click();
    check(step===12 && $("results").children.length===12);
    check(document.documentElement.scrollWidth <= window.innerWidth);
}
document.body.dataset.tested=cases;
</script>
""".replace("@@CASES@@", json.dumps(examples))
    with TemporaryDirectory() as work:
        audit = Path(work)/"test.html"
        audit.write_text(page.replace("</body>", test+"</body>"))
        for size in ("1200,1640", "390,2000"):
            cmd = ["google-chrome", "--headless", "--no-first-run", "--disable-gpu",
                   "--window-size="+size, "--user-data-dir="+work+"/chrome"]
            run = subprocess.run([*cmd, "--dump-dom", audit.as_uri()], check=True,
                                 text=True, stdout=subprocess.PIPE, timeout=40)
            assert '<body data-tested="128">' in run.stdout
            capture = path.parent/("stream-"+size.split(",")[0]+".png")
            subprocess.run([*cmd, "--screenshot="+str(capture), path.as_uri()],
                           check=True, timeout=40)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), "--check" in sys.argv)
