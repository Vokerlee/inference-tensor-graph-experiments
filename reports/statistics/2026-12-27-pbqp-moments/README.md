# Reuse displaced products when building the PBQP graph

[Whole export](../2026-12-27-pbqp-direct/README.md) ·
[Triangular search](../2026-12-27-pbqp-tree/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Construct the patch Gram matrix from relative displacements with
boundary corrections. This cut total export time on both hosts at
identical file bytes. Further speeding up code selection alone could
not produce this effect because it already took less than one percent
of export time. The reduction concerns fitting, not decoding.

## Why 13 products suffice in the interior

Let D be the rectangular image domain and X(u) the column of input
channels at pixel u, zero outside D. Let a and b denote two of the
nine offsets in a stride-one 3 × 3 convolution with one pixel of
zero padding. In the unnormalized patch Gram matrix, their block is

    H[a,b] = sum over p in D of X(p+a) X(p+b)ᵀ
           = sum over u in D+a of X(u) X(u+d)ᵀ,   d = b−a.

Start with R[d], the same sum over all integer u. Only 25 differences
are possible and R[−d] = R[d]ᵀ. This leaves 13 products over full
overlaps, compared with 81 ordered or 45 symmetric tap pairs.
For a square k by k stencil the corresponding count is
((2k−1)²+1)/2. This is a count of distinct interior products, not a
runtime prediction or a claim that boundary work vanishes.

## Why the boundaries matter

Subtract contributions with u outside D+a. For a coordinate where
a and b differ, requiring u and u+d inside D already removes the
excluded edge for a three-tap stencil. For a shared vertical offset
of +1 the top row must be subtracted. For −1 subtract the bottom row.
Apply the analogous rule to left and right columns. If both strips
are subtracted, add their common corner once. For example, on a
constant scalar H by W image the (+1,+1) diagonal block counts
HW−H−W+1 sites, not HW.

The implementation pads two zero columns between consecutive rows
and two zero rows between images, so linear index shifts up to two
pixels in either direction cannot introduce wraparound products.
The target cross term needs nine displacements with one offset fixed
at zero. Sum over images and divide by the number of output sites.
The code handles finite rectangular tensors at least 3 by 3. Other
strides, dilation, reflection padding and wider filters require their
own boundary treatment.

## Paired preparation times

The alternative changes only the construction of the Gram matrix,
the target cross product and target energy. Both use the same direct
four-worker feedback solver and CPU precision. Input latents, scales,
layer order, independently checked losses and file writer are shared.
Five shuffled paired exports follow one warm-up per method. Times
are medians in seconds. Ratios are medians of paired ratios with the
observed range across all five runs.

| Decoder and CPU | Stage | Explicit patches | Reuse | Ratio [min, max] |
|---|---|---:|---:|---:|
| TAESD3, Xeon 6973P-C | Statistics | 6.887 | 2.488 | 2.764 [2.686, 2.861] |
| | Full export | 13.632 | 9.293 | 1.457 [1.413, 1.542] |
| TAEF1, EPYC 9V45 | Statistics | 7.214 | 5.019 | 1.439 [1.415, 1.481] |
| | Full export | 13.078 | 10.916 | 1.199 [1.184, 1.235] |

Whole export runs from eight precomputed calibration latents through
the checked fit and file write. Loading the original model and encoding
the photographs precede the timer. Reload is checked afterwards.
The explicit control uses PyTorch unfold and matrix products on each
image. Reuse batches images and reorganizes storage as well as avoiding
duplicate arithmetic. This test compares the implementations, without
isolating arithmetic reduction from batching or memory layout. Ratios
from the separate solver timing study cannot be multiplied by these.
In the raw records, tree denotes correlation reuse and patch denotes
unfold. Both paths use the same tree solver.

## Numerical checks

Sixteen integer cases cover four rectangular sizes, two images at a
time, flips and constant inputs. All entries of all three statistics
match exactly. On the actual 33 layers in each job, the maximum
entrywise discrepancy divided by the greater of one and the reference
peak was below 2 × 10^-14 for every statistic. Omitting border terms
gave relative Frobenius discrepancies from 0.59% to 7.44% on TAESD3
and 0.54% to 20.33% on TAEF1. This last number is an error in the
Gram matrix, not image error.

Within each job all five timed pairs and warm-up pairs produced
identical file hashes and zero output MSE on calibration inputs.
Floating-point reduction orders differ, so this is not guaranteed on
another host. The TAEF1 hash also matches the mixed feedback file in
the [generated-input comparison](../2026-12-27-pbqp-generated/README.md).
The TAESD3 hash matches the [original feedback study](../2026-12-27-pbqp-feedback/README.md).

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52141404919) ·
[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/71ad80ba63b63c0a08bece6d5d5b420b66005900/.github/workflows/pavt-moments.yml) ·
[Products](../../../scripts/pbqp_correlations.py) ·
[Oracle and timing](../../../scripts/pbqp_correlations_eval.py) ·
[TAESD3](taesd3/moments.json) · [TAEF1](taef1/moments.json).
