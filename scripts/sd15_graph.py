"""Reconstruct the matrices of a single SD 1.5 denoiser call from the archive."""

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

SOURCE = Path("data/sd15-grouped-rows-20261227/sd15-shapes.json")
TEXT = 77


@dataclass(frozen=True)
class Product:
    site: str
    family: str
    rows: int
    inner: int
    outputs: int
    copies: int = 1

    def macs(self):
        return self.rows * self.inner * self.outputs * self.copies


def resolution(name):
    if name.startswith("down_blocks."):
        side = 64 >> int(name.split(".")[1])
        return side // 2 if ".downsamplers." in name else side
    if name.startswith("up_blocks."):
        side = 8 << int(name.split(".")[1])
        return side * 2 if ".upsamplers." in name else side
    if name.startswith("mid_block."):
        return 8
    assert name in {"conv_in.weight", "conv_out.weight"}
    return 64


def learnable(shapes):
    """Combine only same-source projections, counting each weight once."""
    pending = {key for key, dims in shapes.items() if len(dims) > 1}
    while pending:
        name = min(pending)
        pending.remove(name)
        out, inner, *spatial = shapes[name]
        assert name.endswith(".weight")
        if name.startswith("time_embedding.") or name.endswith("time_emb_proj.weight"):
            yield Product(name, "time", 1, inner, out)
            continue
        tokens = resolution(name) ** 2
        if spatial == [3, 3]:
            family = "stride" if ".downsamplers." in name else "spatial"
            yield Product(name, family, tokens, 9 * inner, out)
            continue
        assert spatial in ([], [1, 1])
        if name.endswith(".to_k.weight"):
            # Lexical order visits K first.
            cross = ".attn2." in name
            other = ["v"] if cross else ["q", "v"]
            for key in other:
                partner = name.replace(".to_k.", f".to_{key}.")
                pending.remove(partner)
                assert shapes[partner] == shapes[name]
            label = "kv" if cross else "qkv"
            name = name.replace(".to_k.", f".to_{label}.")
            out *= len(other) + 1
            if cross:
                assert inner == 768
                yield Product(name, "text", TEXT, inner, out)
                continue
        assert not name.endswith(".to_v.weight")
        yield Product(name, "point", tokens, inner, out)


def attention(shapes):
    """Generate score and value products for each self and cross attention."""
    for name in sorted(shapes):
        if not name.endswith(".to_q.weight"):
            continue
        out, inner = shapes[name]
        assert out == inner and out % 8 == 0
        head = out // 8
        pixels = resolution(name) ** 2
        keys = TEXT if ".attn2." in name else pixels
        prefix = name.removesuffix(".to_q.weight")
        yield Product(prefix + ".scores", "scores", pixels, head, keys, 8)
        yield Product(prefix + ".values", "values", pixels, keys, head, 8)


def graph():
    data = json.loads(SOURCE.read_text())
    config = data["config"]
    assert config["sample_size"] == 64 and config["attention_head_dim"] == 8
    assert config["block_out_channels"] == [320, 640, 1280, 1280]
    shapes = data["shapes"]
    weights = list(learnable(shapes))
    matrix_parameters = sum(prod(shape) for shape in shapes.values() if len(shape) > 1)
    assert sum(site.inner * site.outputs for site in weights) == matrix_parameters
    heads = list(attention(shapes))
    assert len(heads) == 16 * 2 * 2
    return weights + heads, {"parameters": sum(map(prod, shapes.values())),
                             "matrix_parameters": matrix_parameters,
                             "matrix_weights": sum(len(s) > 1 for s in shapes.values()),
                             "after_fusion": len(weights), "head_groups": len(heads)}
