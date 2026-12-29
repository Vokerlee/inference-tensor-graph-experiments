"""Two physical layouts for each backbone. The final head remains FP32."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights, MobileNet_V2_Weights, convnext_tiny, mobilenet_v2,
)
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.transforms import InterpolationMode
from torchvision.transforms._presets import ImageClassification

from pbqp_axis_runtime import AxisGraph, Matrix, SHA, TOKEN, convert
from pbqp_kernel_plan import FORMATS, OPTIONS, mode
from pbqp_kernel_runtime import Graph, STORAGE, layout


DEIT_SHA = "52fa3d9d746c967a02a6765fa31368eb481d52cea269798a4a33c172f1c03242"


def load_weights(path, digest):
    if sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"checkpoint checksum mismatch for {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def transpose(x, state):
    return x.T.contiguous() if state else x.contiguous()


@dataclass
class Network:
    blocks: list
    options: list  # (binary request, exit, implementation)
    initial: int
    start: object
    finish: object
    store: object  # canonical values to physical layout
    restore: object  # physical values to canonical logical shape
    reference: object
    transform: object
    weights: str


def mobile():
    weights = MobileNet_V2_Weights.IMAGENET1K_V2
    model = mobilenet_v2(weights=weights).eval()
    graph = Graph(model)
    options = [(int(mode(o) == 3), FORMATS[o[-1]], o) for o in OPTIONS if mode(o) in (0, 3)]

    def classify(x):
        return graph.classifier(graph.tail(x).mean((2, 3)))

    def embed(image):
        return layout(graph.head(image), 1)

    return Network([b.run for b in graph.blocks], options, 1, embed, classify, layout,
                   lambda x, p: x, model, weights.transforms(), weights.url)


def resmlp():
    graph = AxisGraph(load_weights("resmlp.bin", SHA))
    choices = list(product((0, 1), repeat=3)) + [(2, 2, 2)]
    options = [(int(o[0] == 2), int(o[-1] == 1), o) for o in choices]

    def kernel(block):
        def run(x, opt):
            state = int(x.shape[0] == 384)
            return block.run(convert(x, state, TOKEN[opt[0]]), opt)
        return run

    return Network([kernel(b) for b in graph.blocks], options, 0, graph.embed,
                   graph.classify, transpose, transpose, graph.reference,
                   ImageClassification(crop_size=224, resize_size=256,
                                       interpolation=InterpolationMode.BICUBIC), SHA)


def matrix(module):
    return Matrix({"m.weight": module.weight, "m.bias": module.bias}, "m")


def product_choices():
    # Normal or transposed output matrix. INT8 always emits contiguous rows.
    return [(0, b, (a, b)) for a, b in product((0, 1), repeat=2)] + [(1, 0, (2, 2))]


def conv_block(downsample, layer):
    dw = [deepcopy(layer.block[0]).to(memory_format=fmt) for fmt in STORAGE]
    norm, expand, project = layer.block[2], matrix(layer.block[3]), matrix(layer.block[5])

    def run(x, opt):
        a, b = opt
        x = downsample(x)
        n, c, h, w = x.shape
        y = dw[a % 2](layout(x, a % 2))
        u = norm(y.permute(0, 2, 3, 1)).reshape(h*w, c)
        hidden = F.gelu(expand.apply(transpose(u, a == 1), a, 0))
        v = convert(hidden, a == 1, b == 1)
        z = project.apply(v, b, 0)
        if b == 1:
            z = z.reshape(n, c, h, w)
        else:
            z = z.reshape(n, h, w, c).permute(0, 3, 1, 2)
        return layout(x, int(b != 1)) + layer.layer_scale * z

    return run


def convnext():
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    model = convnext_tiny(weights=weights).eval()
    blocks = []
    for stage in range(1, 8, 2):
        for j, layer in enumerate(model.features[stage]):
            down = model.features[stage-1] if j == 0 and stage > 1 else torch.nn.Identity()
            blocks.append(conv_block(down, layer))
    options = [(m, 1-f, opt) for m, f, opt in product_choices()]
    return Network(blocks, options, 1, lambda x: layout(model.features[0](x), 1),
                   lambda x: model.classifier(model.avgpool(x)), layout,
                   lambda x, p: x, model, weights.transforms(), weights.url)


def deit_reference(params):
    """Check all FP32 candidates against torchvision's multi-head attention."""
    net = VisionTransformer(image_size=224, patch_size=16, num_layers=12,
                            num_heads=6, hidden_dim=384, mlp_dim=1536)
    mapping = {"conv_proj": "patch_embed.proj", "encoder.ln": "norm", "heads.head": "head"}
    state = {"class_token": params["cls_token"], "encoder.pos_embedding": params["pos_embed"]}
    for i in range(12):
        dst, src = f"encoder.layers.encoder_layer_{i}.", f"blocks.{i}."
        for name, old in [("ln_1", "norm1"), ("ln_2", "norm2"),
                          ("self_attention.out_proj", "attn.proj"),
                          ("mlp.0", "mlp.fc1"), ("mlp.3", "mlp.fc2")]:
            mapping[dst+name] = src+old
        for key in ("weight", "bias"):
            state[dst+"self_attention.in_proj_"+key] = params[src+"attn.qkv."+key]
    for dst, src in mapping.items():
        for key in (".weight", ".bias"):
            state[dst+key] = params[src+key]
    net.load_state_dict(state, strict=True)
    return net.eval()


def deit_block(layer, state, prefix):
    qkv = Matrix(state, prefix+"attn.qkv")
    projection = matrix(layer.self_attention.out_proj)
    expand, contract = matrix(layer.mlp[0]), matrix(layer.mlp[3])

    def run(x, opt):
        a, b = opt
        logical = x if x.shape[1] == 384 else x.T
        variant = 2 if a == 2 else 0
        packed = qkv.apply(layer.ln_1(logical), variant, 0)
        q, k, v = packed.view(197, 3, 6, 64).permute(1, 2, 0, 3).unbind(0)
        context = F.scaled_dot_product_attention(q[None], k[None], v[None])
        attended = context[0].transpose(0, 1).reshape(197, 384)
        projected = projection.apply(transpose(attended, a == 1), a, 0)
        middle = projected + (logical.T if a == 1 else logical)
        values = middle.T if a == 1 else middle
        wide = F.gelu(expand.apply(layer.ln_2(values), variant, 0))
        result = contract.apply(transpose(wide, b == 1), b, 0)
        return result + (values.T if b == 1 else values)

    return run


def deit():
    state = load_weights("deit.bin", DEIT_SHA)
    model = deit_reference(state)
    blocks = [deit_block(layer, state, f"blocks.{i}.")
              for i, layer in enumerate(model.encoder.layers)]

    def embed(x):
        patches = model.conv_proj(x).flatten(2).transpose(1, 2)
        return (torch.cat((model.class_token, patches), dim=1) + model.encoder.pos_embedding)[0]

    return Network(blocks, product_choices(), 0, embed,
                   lambda x: model.heads(model.encoder.ln(x[0:1])),
                   transpose, transpose, model,
                   ImageClassification(crop_size=224, resize_size=248,
                                       interpolation=InterpolationMode.BICUBIC), DEIT_SHA)


MODELS = {"convnext": convnext, "deit": deit, "mobile": mobile, "resmlp": resmlp}
