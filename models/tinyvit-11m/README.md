# TinyViT-11M

[Checkpoint and config](https://huggingface.co/timm/tiny_vit_11m_224.dist_in22k_ft_in1k/tree/47df2afc2abd1405d5917a6ceabf9b921ca3d5ad) ·
[Implementation](https://github.com/huggingface/pytorch-image-models/blob/v1.0.22/timm/models/tiny_vit.py) ·
[Return study](../../reports/statistics/2026-12-30-tinyvit-return/README.md) ·
[Static column packets](../../reports/statistics/2026-12-30-column-packets/README.md) ·
[Value delivery](../../reports/statistics/2026-12-30-value-delivery/README.md)

## Graph

The 224-pixel classifier has stage widths 64, 128, 256, 448 and
depths 2, 2, 6, 2. In stage three each attention block projects
the same normalized 256-component vector to query, key and value
coordinates. There are eight heads with 32 coordinates per head
per projection. The checkpoint interleaves the three sets inside
each head. At 14 × 14 spatial positions the attention window
covers the entire feature map.

## Measurement boundary

The [runner](../../scripts/tinyvit_return.py) pins the 44,070,040-byte
safetensors file by SHA-256 and eight scikit-image samples by Git
object identifier. It runs one batch of eight with the timm evaluation
transform (bicubic, center crop, ImageNet normalization). The samples
are unlabelled probes for comparing numerical paths.

The six QKV operations use signed four-bit weight codes per
output and eight-bit activation coding per position in the proposed
path. The codes have peaks 7 and 127. Scales are floating point.
All other operations remain FP32. The [measurements](../../reports/statistics/2026-12-30-tinyvit-return/tinyvit-return.json)
separate restoring the quantized result from differences introduced
by this quantization itself. Throughput on a device and classification
accuracy remain unmeasured.

## Final-stage attention

Each of the two final blocks has 49 tokens and 14 heads with
32 value components per head. The normalized 448-channel vector
feeds an interleaved query, key and value projection. After attention
the concatenated head outputs feed another 448-channel projection.
The value delivery comparison keeps the query and key branches
unchanged. Its W4 value rows, folded eight-bit output weights and
pruning masks are proposed controls, not checkpoint properties.

[Restoring the query mean](../../reports/statistics/2026-12-30-query-repair/README.md)
uses the same two interventions. The second block is sensitive to
which tokens receive attention mass. Simple input centering leaves
113.63% projected relative error versus 45.86% with head-specific
restoration. Both figures use the dense quantized output as reference.

### Changing scales on the input

[Four-quarter shifts](../../reports/statistics/2026-12-30-scale-tiling/README.md)
use the same 448-input integer value matrices. Both have full column
rank. Every probe window contains a pair of scale masks differing
on just one quarter. That suffices to separate two ordinary reduction
chunks from two with an internal scale boundary for exact execution
of the full code domain. Independent paired peak scales give smaller
logit error against the original model in both blocks.

[Output slices](../../reports/statistics/2026-12-30-tile-bounds/README.md)
retain sufficient local independence on one triple of row tiles
in the first block and all four triples in the second. This permits
a lower bound on visits with shared inputs and independent slice
selection. No singleton tile passed the certificate.

## Stage-three activation storage

[Row balance](../../reports/statistics/2026-12-30-row-balance/README.md)
uses the six existing W4 matrices. Under the uniform four-bit code's
maximum error at every row, five matrices exclude even one bit of
savings from independent channel records on the full byte grid. In
the first matrix a nonbinary code saves bits, but all six projections
still require 98 payload units of 256 bytes.

[Residual groups](../../reports/statistics/2026-12-30-group-residual/README.md)
test a different interface on the same weights. For centered byte inputs
and three retained bits per channel, exact residual sums for any fixed
partition meeting all four-bit row bounds need at least 263 to 333
additional bits per token, depending on the block. Only 256 bits are free.
