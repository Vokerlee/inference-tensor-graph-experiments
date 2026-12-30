# Which low value words must a trained attention reader see?

The [earlier packet test](../2026-12-20-attention-window-packets/README.md)
assigned precision to contiguous positions under an error allowance.
Here the matrix is different. A route selects 16 spatial regions.
All heads and query tokens share the same packet mask. Can one
skip an entire low word after seeing the scores, before seeing
any of the values? The prediction was that exact integer output
would still require most of those words, whereas a declared unit
error could make a different address decision feasible.

## Source and comparisons

Use the [Birder implementation](https://github.com/birder-project/birder/blob/937b06e7c4eebab85f9f7ec199ec4774f7581050/birder/net/biformer.py)
and [frozen classifier](https://huggingface.co/birder-project/biformer_s_il-all/tree/b4faf9f5b532daa05c32dec3a2e57695859769fe).
Strict load, checkpoint SHA-256
`ecce546d5adde5cc335a98245b9cc7fddb0ba43628b0d105d974ae6537cbacf7`.
The four unlabelled probes from scikit-image exercise the operator,
not the task distribution. Resize to 384 square with bicubic filtering
and use the model RGB statistics. Input revision and Git blob IDs are
in the script. No calibration or policy tuning on the images.

All 18 stage-three blocks have 144 query regions of four tokens.
Each region selects 16 source regions shared by eight heads of
32 channels. Every selected value region contains 1024 scalars.
Store its top two and bottom two bits in separate 256-byte words.
All high words are read. The experiment changes only the value path
of the matrix product. The convolutional positional branch still
receives the original local values.

1. FP32 uses the original model and supplies the baseline logits.
2. Full V4 rounds the softmax coefficients times 32768 to nearest
   even integers and divides the dot by their actual sum. One scale
   per channel, peak absolute value over the spatial grid divided
   by seven with a floor of 1e-12. Values round and clip to signed
   four-bit codes. Round the weighted average to an integer before
   restoring the scale. This is the reference for local error.
3. Fixed3 omits one least significant bit everywhere. It still needs
   both words on this layout. A different physical packing can have
   a different cost.
4. Tail scans the selected regions in reverse coarse routing order.
   It suppresses a low word if the total skipped mass remains at
   most two thirds in **each** of the 32 rows. Continue after a
   rejection. No separate fine score sort.

For each compressed pass, replace missing bits by all zeros and
all ones, bound the two rounded outputs and return the nearest-even
integer midpoint of the bounds. A single dot on the lower endpoints
plus the omitted width suffices. Verify every output against the full
code at those very inputs. The network reruns independently for each
policy, including scores and routing. Drift compares final logits.
The counterfactual masks and optimality tests below use the full V4
pass only. Trace overlap between policies is not assumed.

## Independent of the actual values

Let W be a row sum and M the total weight of hidden low packets.
The numerator width is 3M. If 3M ≤ 2W, translation by two output
codes preserves even rounding and the two answers differ by at
most two. This yields a decoder within one unit. The tolerance is
a design case, without a claim about task accuracy.

A converse works for every mask using one witness per row. Let S
be the greatest subset sum no larger than W/8 and g = W − 8S.
Set the corresponding values to −4 and the others to −8. All low
bits vanish. The output rounds to −8. Setting the hidden low bits
to ones changes that answer whenever 6M > g, and changes it by
at least three whenever 6M > 4W + g. Hence the former condition
rules out exact recovery and the latter rules out unit tolerance.
Each witness is an operator input with fixed scores. It need not
be a reachable image activation.

Enumerate every mask using the inner and outer tests. The largest
number of safe omissions and the largest number not ruled out bound
the true optimum. Intersect the respective feasible sets within a
block across every query and image for a strong static control.
It may choose any subset of the 16 **route ranks** for each block,
with the benefit of the entire trace. This is not a guarantee for
unseen scores. Check uniform and one-hot rows, exhaust every visible
prefix for pairs of weights 0 through 12 and test a strict example
at 67 and 33. At the latter weights one packet may be dropped even
though the conservative test rejects it.

## Result on full V4 scores

There are 10,368 routes, 32 rows per route. All 165,888 selected
low words have a row forcing their read for exact answers. The
raw weights sum to 32,758–32,778. No packet is entirely zero.

| Unit-error policy | Low words omitted | All words read, no reuse |
|---|---:|---:|
| Fixed3 on this two-word layout | 0 | 331,776 |
| Best fixed rank mask per block on these scores | 26,496 | 305,280 |
| Reverse scan | 92,294 | 239,482 |
| Best certified mask per route | 103,282 | 228,494 |
| Upper limit on omissions per route, summed | 103,284 | at least 228,492 |

The two bounds agree on the maximum count for 10,366 routes,
and on all 18 fixed-rank optima. The scan attains the upper
limit on 3,235 routes and at least 89.35% of the possible
omissions in aggregate. It saves 21.55% of the words against
the best fixed rank policy on the same scores with no reuse.
No claim of a fastest selector follows. Exhaustive search was
an offline comparator.

For one query region the necessary test also applies to the
worst case of an adaptive raw reader. Assign the four distinct
row witnesses of each head to four of its 32 independent value
channels, at the same time. Run the selector on those values.
Setting the missing suffixes to ones on one challenge channel
leaves every observed word unchanged. Its decisions and output
must be the same, so the outer condition holds on that path.
This statement is per route. A different worst input may be
needed for a different route.

| Query regions sharing distinct words | All words on full pass | Scan on full scores | All words on scan pass | Scan on own scores |
|---|---:|---:|---:|---:|
| 1 | 331,776 | 239,482 | 331,776 | 239,458 |
| 4 contiguous | 179,756 | 135,672 | 179,230 | 135,545 |
| 144, whole block | 18,502 | 17,112 | 18,480 | 17,188 |

A word is counted once per source region and plane pair in each
reuse group. One query that requests the low word suffices to
charge it. The scan reduction falls from 27.82% to 7.51% on
the same full scores. With complete reuse the full V4 grid
fits in 72 KiB per block. The numbers count one read boundary,
excluding positional access, cache fills elsewhere, scale
delivery, softmax, the scan and reconstruction. The original
operator gathers V before the fine scores are available. A late
decision requires a change in ordering. These are not timing
or energy measurements.

## End of network

| Probe | Full vs FP32 | Fixed3 vs FP32 | Scan vs FP32 | Fixed3 vs full | Scan vs full |
|---|---:|---:|---:|---:|---:|
| Astronaut | 0.08898 | 0.19472 | 0.12912 | 0.21210 | 0.15916 |
| Camera | 0.12740 | 0.17490 | 0.19883 | 0.21163 | 0.22635 |
| Chelsea | 0.11265 | 0.21260 | 0.20201 | 0.19293 | 0.18301 |
| Coffee | 0.07950 | 0.18392 | 0.17411 | 0.18474 | 0.21940 |

Each entry is the L2 norm of the logit difference divided by
the L2 norm of the second named output. The scan changes
2,716,041 local integer outputs against 5,200,819 for Fixed3,
out of 10,616,832 in each pass. The local unit bound holds
throughout. Neither method wins consistently on final drift.
All original probes yield the **same** top class, 502. Keeping
that index on these probes supplies no recognition evidence.
The model is a distinct 384-pixel variant. Do not infer the
read quota or the class performance of a 224-pixel model.

## Reproduction

[Hosted CPU run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52843891995) ·
[Frozen program](https://github.com/Vokerlee/inference-tensor-graph-experiments/tree/ab018c80841cff626ad1908f9a33faf306367693/scripts) ·
[Workflow](https://github.com/Vokerlee/inference-tensor-graph-experiments/blob/ab018c80841cff626ad1908f9a33faf306367693/.github/workflows/routed-value.yml) ·
[Versions](environment.txt) · [Block counts and logits summary](routed-value.json)

Use the revision containing this report (program unchanged),
Linux x86-64, Python 3.12.16 and
the CPU wheels. From the repository root in an isolated environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r reports/statistics/2026-12-31-routed-value/environment.txt
python -B scripts/biformer_value.py
```

The run fetches the pinned checkpoint and four small images.
Floating reductions and the top-k route can depend on the host.
The original JSON SHA-256 is
`59c842459a795b64df622914b1d3e2156ba7306283aa4999ceec15578bf8595e`.
Each image and mode has one layer record per block. Sum the
two columns of `words_N` separately. The second is always
the scan under that mode's scores. Each fixed-rank limit is
per route, reused 576 times per block. Revisit the application
if a target offers an exposed V port with known overlap, or
if independent labelled inputs can establish a task allowance.
