"""Run one full inference route per code and image, comparing offline execution."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_lookahead import load_profile, offline, transitions
from layout_message_table import Decoder, compile_image
from layout_replay import inputs, physical_cost


def check(word, code, decoder, tables, name, data, graph, images):
    target, best = offline(*tables[:3], word)
    masks, options = tables[3:]
    full = tuple(options[k] for k in best)
    digest = sha256()
    errors = []
    actual = list(decoder.stream(iter(word), code))
    plan = tuple(options[k] for k in actual)
    assert tuple(map(masks, plan)) == tuple(word)
    assert physical_cost(name, data["rows"], data["final_ns"], plan) == target
    for image in images:
        seen = []

        def requests():
            for i, mask in enumerate(word):
                assert len(seen) == i
                yield mask

        def stream():
            for k in decoder.stream(requests(), code):
                seen.append(k)
                yield options[k]

        live = graph.run(image, stream())
        assert seen == actual
        reference = graph.run(image, full)
        assert torch.isfinite(reference).all() and torch.isfinite(live).all()
        if actual == best:
            assert torch.equal(reference, live)
        errors.append(float((reference - live).abs().max()))
        for y in (live, reference):
            digest.update(y.contiguous().numpy().tobytes())
    return dict(word="".join(map(str, word)), message=code, price_ns=target, emitted=actual,
                offline=best, max_absolute_diff=errors, digest=digest.hexdigest())


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = "fbgemm"
    torch.manual_seed(802)
    out = Path("out")
    out.mkdir()
    for model in ("axis", "mobile"):
        torch.set_num_threads(1)
        graph, _, images = inputs(model, load_profile(model)[3])
        assert len(images) == 10
        for path in sorted(REPLAY.glob(model+"-?-?.json")):
            key = path.stem
            torch.set_num_threads(int(key.split("-")[1]))
            data = json.loads(path.read_bytes())
            tables = transitions(model, data["rows"], data["final_ns"])
            policy = Advice(tables[:3])
            image = compile_image(policy)
            decoder = Decoder(image)
            records = [check(word, policy.encode(word), decoder, tables, model, data, graph, images)
                       for word in policy.witnesses()]
            records.sort(key=lambda r: r["message"])
            assert [r["message"] for r in records] == list(range(decoder.count))
            print(key, len(records), "different routes",
                  sum(row["emitted"] != row["offline"] for row in records),
                  "different tensors", sum(d != 0 for row in records for d in row["max_absolute_diff"]))
            report = dict(source=sha256(path.read_bytes()).hexdigest(),
                          decoder=sha256(image).hexdigest(), records=records)
            (out/path.name).write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
