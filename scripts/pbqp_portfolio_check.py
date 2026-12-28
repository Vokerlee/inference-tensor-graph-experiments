"""Rebuild every eligibility mask and exercise both proof modes in Chrome."""

import json
from pathlib import Path
import subprocess
import sys


def scheduling(folder, model, records):
    record = json.loads((folder/"schedules"/"tapes.json").read_text())[model]
    target = record["free"]
    witnesses = {int(g.split("/")[1]): w for g, w in target["weights"].items()}
    assert target["lanes"] == record["backups"] + 1
    rows = []
    for layer, batch in enumerate(records["current"]):
        for channel, vol in enumerate(batch["volume"]):
            g = layer*64 + channel
            prices = [col[channel] for col in batch["counts"]]
            deadline = 2*min(prices)
            if vol > deadline or g in witnesses:
                valid = [[j, w] for j, w in enumerate(prices+[vol]) if w <= deadline]
                rows.append([g, deadline, witnesses.get(g, 0), valid])
    return dict(rows=rows, scale=target["scale"], cut=target["cut"],
                tapes=record["tapes"], misses=record["exceptions"])


def payload(folder):
    archive = json.loads((folder/"coverage"/"covers.json").read_bytes())
    models = {}
    for model in ("taef1", "taesd3"):
        data = json.loads((folder/model/"races.json").read_bytes())
        rows = []
        both = []
        for layer in data["current"]:
            for channel, actual in enumerate(layer["volume"]):
                prices = [col[channel] for col in layer["counts"]]
                choices = [j for j, t in enumerate(prices) if t <= 2*min(prices)]
                both.append(set(choices))
                eligible = int(actual <= 2*min(prices))
                bits = sum(1 << j for j in choices)
                rows.append(f"{eligible}{bits:08x}")
        assert len(rows) == 2112
        item = dict(orders=data["library"], rows="".join(rows))
        for mode, suffix in (("fixed", ""), ("adaptive", "-volume")):
            result = archive[model+suffix]["factors"]["2"]
            witnesses = result["contrary"]
            if mode == "adaptive":
                assert all(rows[g][0] == "0" for g in witnesses)
            if mode == "adaptive" or model == "taef1":
                assert len(witnesses) == len(result["portfolio"])
                for i, g in enumerate(witnesses):
                    assert all(both[g].isdisjoint(both[j]) for j in witnesses[:i])
            item[mode] = dict(portfolio=result["portfolio"], contrary=witnesses)
        item["schedule"] = scheduling(folder, model, data)
        models[model] = item
    return json.dumps(models, separators=(",", ":"))


def main():
    data = payload(Path("reports/statistics/2026-12-28-pbqp-geometry/races"))
    path = Path("docs/pbqp-portfolio.html")
    document = path.read_text()
    old = document.split('<script id="census" type="application/json">')[1].split('</script>')[0]
    if "--update" in sys.argv:
        document = document.replace(old, "\n"+data+"\n")
        path.write_text(document)
    else:
        assert old.strip() == data
    checks = """
<script>
function check(value) {
    if (!value) throw new Error("failed check");
}
let verified = 0;
for (const [model, fixed, geom, only] of [["taesd3",14,5,89],["taef1",18,8,76]]) {
    get("network").value = model;
    get("network").dispatchEvent(new Event("change"));
    const minLanes = model === "taef1" ? 5 : 4;
    check(Number(get("slotsneeded").textContent) === minLanes);
    for(let i=1;i<minLanes;++i){
        get("lanes").value=i;
        get("lanes").dispatchEvent(new Event("change"));
        const missing = Number(get("failures").textContent);
        check(i===1 ? missing===only : missing>0);
        check(get("result").textContent.includes("expansions short"));
    }
    get("enough").click();
    check(get("failures").textContent==="0");
    check(get("events").children.length>0);
    for (const rule of [true,false]) {
        if (rule !== useRule) get("rule").click();
        check(Number(get("best").textContent) === (rule ? geom : fixed));
        check(document.documentElement.scrollWidth <= window.innerWidth);
        check(covered.length === 2112 && covered.every(Boolean));
        for (const id of [...chosen]) {
            buttons[id].click();
            check(!covered.every(Boolean));
            buttons[id].click();
            check(covered.every(Boolean));
            ++verified;
        }
        get("clear").click();
        check(Number(get("misses").textContent) === (rule ? only : 2112));
        if (rule) {
            for (let j=0; j<active.contrary.length; j++) get("proof").children[j].click();
            check(covered.every(Boolean));
        }
        get("optimal").click();
        get("omit").click();
        check(document.querySelector("#proof .bad"));
        get("map").children[31].click();
        check(get("selected").textContent.startsWith("Layer 31"));
    }
}
document.body.dataset.verified = verified;
</script>
"""
    test = Path("test-portfolio.html")
    test.write_text(document.replace("</html>", checks+"</html>"))
    for size in ("1280,1770", "390,2850"):
        cmd = ["google-chrome", "--headless", "--no-first-run", "--disable-gpu",
               "--window-size="+size]
        result = subprocess.run([*cmd, "--dump-dom", test.resolve().as_uri()],
                                check=True, stdout=subprocess.PIPE, text=True, timeout=40)
        assert '<body data-verified="43">' in result.stdout
        subprocess.run([*cmd, "--screenshot=cover-"+size.split(",")[0]+".png",
                        path.resolve().as_uri()], check=True, timeout=40)


if __name__ == "__main__":
    main()
