"""Execute the scheduled precision stream and the full-word plans on the same images."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from layout_advance import datasets
from layout_cuts import frontiers
from layout_lookahead import load_profile, offline, transitions
from layout_release import FLAGS, PROFILES, Release
from layout_replay import inputs, physical_cost


def tie(game):
    """Two optimal paths in the reduced graph must differ at a boundary."""
    layers, end, start = game
    prefix, suffix = frontiers(layers, start, end)
    for i in range(1, len(layers)+1):
        for (u, v), left in prefix[i].items():
            if u is None or v is None:
                continue
            for (p, q), right in suffix[i].items():
                if u+p == v+q:
                    return dict(word=left+right, cut=i)
    return None


def replay(graph, tests, tables, name, source, calendar, word):
    controller = Release(tables[:3], calendar)
    masks, options = tables[3:]
    target, best = offline(*tables[:3], word)
    planned_path = tuple(options[k] for k in best)
    streamed = []
    observed = []
    diffs = []
    fingerprint = sha256()

    def respond(i, batch):
        assert len(streamed) == i-1
        observed.extend(batch)
        return [word[j-1] >> b & 1 for j, b in batch]

    def stream():
        for action in controller.emit(respond):
            streamed.append(action.implementation)
            yield options[action.implementation]

    for image in tests:
        observed.clear()
        streamed.clear()
        out = graph.run(image, stream())
        assert len(set(observed)) == len(observed) == len(word)*calendar["width"]
        actual = tuple(options[k] for k in streamed)
        assert tuple(map(masks, actual)) == tuple(word)
        assert physical_cost(name, source["rows"], source["final_ns"], actual) == target
        expected = graph.run(image, planned_path)
        assert torch.isfinite(expected).all() and torch.isfinite(out).all()
        if streamed == best:
            assert torch.equal(out, expected)
        diffs.append(float((out-expected).abs().max()))
        for y in (out, expected):
            fingerprint.update(y.contiguous().numpy().tobytes())
    return dict(word=word, price_ns=target, emitted=streamed, offline=best,
                max_absolute_diff=diffs, digest=fingerprint.hexdigest())


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    target = Path("out")
    target.mkdir(exist_ok=True)
    calendars = json.loads(FLAGS.read_text())
    tied = {name: tie(games[name]) for name, games in datasets() if len(games) == 1}
    (target/"ties.json").write_text(json.dumps(tied, indent=2)+"\n")
    for model in ("axis", "mobile"):
        torch.set_num_threads(1)
        graph, _, test = inputs(model, load_profile(model)[3])
        assert len(test) == 10
        for path in sorted(PROFILES.glob(model+"-*.json")):
            key = path.stem
            torch.set_num_threads(int(key.split("-")[1]))
            data = json.loads(path.read_bytes())
            tables = transitions(model, data["rows"], data["final_ns"])
            policy = calendars[key]
            words = dict(data["words"])
            assert len(words) == 5
            if policy["witnesses"]:
                a, b = policy["witnesses"][0]["words"]
                words.update(left=a, right=b)
            if tied[key] is not None:
                words.update(tie=tied[key]["word"])
            routes = {label: replay(graph, test, tables, model, data, policy, word)
                      for label, word in words.items()}
            summary = dict(source=sha256(path.read_bytes()).hexdigest(), routes=routes)
            (target/path.name).write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
            different = sum(x["emitted"] != x["offline"] for x in routes.values())
            changes = sum(v > 0 for x in routes.values() for v in x["max_absolute_diff"])
            print(key, len(routes), "routes,", different, "differ,", changes, "output changes")


if __name__ == "__main__":
    main()
