"""Audit message-to-kernel records offline. No CPU inference or fresh timings."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from layout_advice import Advice
from layout_advice_test import REPLAY
from layout_lookahead import offline, transitions
from layout_message_table import Decoder, compile_image


def check(root):
    total = images = 0
    for path in sorted(REPLAY.glob("*-?-?.json")):
        data = json.loads(path.read_bytes())
        observed = json.loads((root / path.name).read_bytes())
        assert sha256(path.read_bytes()).hexdigest() == observed["source"]
        game = transitions(path.stem.split("-")[0], data["rows"], data["final_ns"])[:3]
        policy = Advice(game)
        image = compile_image(policy)
        assert observed["decoder"] == sha256(image).hexdigest()
        table = Decoder(image)
        witnesses = {w for w in policy.witnesses()}
        assert len(witnesses) == len(observed["records"]) == policy.count
        for index, row in enumerate(observed["records"]):
            w = tuple(map(int, row["word"]))
            witnesses.remove(w)
            assert index == row["message"] == policy.encode(w)
            assert list(table.stream(w, index)) == row["emitted"]
            cost, plan = offline(*game, w)
            assert row["price_ns"] == cost and row["offline"] == plan
            assert plan == row["emitted"]
            assert row["max_absolute_diff"] == [0]*10
            assert len(bytes.fromhex(row["digest"])) == 32
            total += 1
            images += 10
        assert not witnesses
    assert (total, images) == (135, 1350)
    print(total, "messages verified,", images, "recorded equal outputs")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
