"""Run a minimum edge-covering suite with one image per complete plan."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_lookahead import load_profile, transitions
from layout_message_replay import check
from layout_message_table import Decoder, compile_image
from layout_replay import inputs
from layout_suite import minimum_suite, tested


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
            suite, cut = minimum_suite(decoder)
            former = [(policy.encode(w), w) for w in policy.witnesses()]
            records = []
            for i, (msg, word) in enumerate(suite):
                assert policy.encode(word) == msg
                index = i % len(images)
                item = check(word, msg, decoder, tables, model, data, graph, [images[index]])
                records.append(dict(image=index, **item))
            print(key, "paths", len(suite), "previous", tested(decoder, former),
                  "all", tested(decoder, suite),
                  "different routes", sum(r["emitted"] != r["offline"] for r in records),
                  "maximum difference", max(r["max_absolute_diff"][0] for r in records),
                  flush=True)
            result = dict(source=sha256(path.read_bytes()).hexdigest(),
                          decoder=sha256(image).hexdigest(),
                          cut=cut, records=records)
            (out/path.name).write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
