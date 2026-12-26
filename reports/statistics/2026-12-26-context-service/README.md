# Moving part of an expansion before a global reply

[Arithmetic](repair.json) · [Issue calendars](calendar.json) ·
[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52005801746)

## What changes

The [projection check](../2026-12-26-context-expansion/README.md)
ended at a W8 accumulator. Keep that matrix and the complete-token
placement. Include an elementwise residual and requantization, then
the first pointwise projection of the next bottleneck. Use the
[block order](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/byobnet.py#L423-L511)
and [widths](https://github.com/huggingface/pytorch-image-models/blob/3832dfe21084ead36484f368c172be48c8987038/timm/models/byobnet.py#L2127-L2138)
of GCResNet-50t. Only the two projection weight tensors are trained.
Use their per-row W8 conversion from the previous test. The activation
source, common update, skip and arithmetic are specified here.
This is a deployment model, not evaluation of the released network.

## Arithmetic and failure control

Generate 4096 unsigned-byte vectors of width 64 and byte skips of
width 256 as specified in [the replay](../../../scripts/context_repair.py).
A position has positive weight one plus its first code squared.
For each channel, floor the weighted mean and subtract 128 to get
a common signed byte vector g. This is one permitted update from
the preceding finite construction. Use a wide sum without saturation.

Compare W(x + g) with Wx + Wg. On both paths arithmetic-shift
the result right nine bits, add the skip, clip to [0,255] and
apply the second 64 by 256 matrix. All 1,048,576 first entries
and 262,144 final entries agree. The identity follows by linearity
independently of these inputs. The replay verifies the implementation.

Clipping x + g into [0,255] before applying W changes 1920
positions and 122,539 final entries. This is a different numerical
contract. A compiler must reject the unmodified bias rewrite
there unless it can establish equivalence for its own domain.

## Model ticks after the reply

One token owner has 2048 complete positions. It receives g at
tick zero. The other owner runs the same schedule. No time for
pairing, forming g, loading weights or obtaining early slots is
silently included in the following post-reply comparison.

- A matrix issue produces up to 128 outputs after 128 ticks.
  One packet is 128 accumulators. The two W panels each need
  one issue per position. The second projection takes one issue
  on the complete 256-byte activated row. All three weight panels
  are resident. Each is used in one contiguous issue phase.
- A vector issue consumes one packet, applies a programmable
  additive bias before the shift, reads the skip and produces
  128 bytes one tick later. The initiation interval is one or
  two. The matrix and vector stages can work concurrently.
- The result queue supports one read and one write with same-tick
  forwarding. Two independent 128-byte activation banks allow
  reads by the second matrix concurrently with vector writes.
  Provide a separate skip stream and final destination. A shared
  port or a panel reload violates this schedule unless charged.
- Keep the 131,072-byte source, 524,288 bytes in the two activation
  banks, 32,768 bytes of weights and two 512-byte bias vectors.
  The skip stream and output destination are additional. Reserve
  the reported early-result queue separately.

Let k first-panel rows have completed before tick zero. Each
requires an earlier issue and a retained 512-byte record. Issue
Wg for each panel before its remaining rows. Apply the result
as a reused bias. Activate the first half for all positions,
then the second half. Start the next matrix only after all W
issues and after its input can be supplied without a gap.
The [checker](../../../scripts/context_service.py) reconstructs
dependencies, port use and queue occupancy from every issue.

| Vector interval | Early packets | Peak queued packets | End of issue, exclusive |
|---:|---:|---:|---:|
| 1 | 0 | 1 | 6146 |
| 1 | 1024 | 1024 | 5122 |
| 1 | 1920 | 1920 | 4226 |
| 1 | 1921 | 1921 | 4225 |
| 1 | 2048 | 2048 | 4225 |
| 2 | 0 | 2048 | 8322 |
| 2 | 2 | 2048 | 8320 |
| 2 | 2048 | 3071 | 8320 |

Add 128 ticks to each issue horizon for the final drain.
At interval one, the smallest k reaching the plateau reserves
983,552 bytes. The forced wait control has at least 6144 matrix
issues even granting free correction. With the two charged
correction issues, 4225 is the first possible horizon on the
given issue path once the vector stage must wait for Wg.

## Strong controls and scope

With ordinary programmable bias the proposed schedule is software.
A dedicated port is unnecessary. If every saved matrix issue
instead costs one extra exclusive vector tick, saving k issues
leaves at least 6144 minus k matrix ticks and 4097 plus k vector
and dependency ticks at interval one. The best lower bound
over k is 5121. This control excludes a folded bias by definition.
An ordinary affine operation with mutable offset belongs to the
faster class. At interval two the waiting program is already
within two ticks of the plateau for this two-bias schedule.

If the early work delays the reply by 1921 ticks or more, it
does not improve the issue horizon over the same waiting program
at interval one. Without useful early slots one must compare
against k = 0. No claim follows for arbitrary graph rewrites,
other instructions, actual chip time or model accuracy.
Revisit on evidence of port contention, a different consumer,
actual pre-reply slack or a narrower accumulator contract.

## Replay

Use Python 3.12.16 and the standard library from the repository root.

```sh
dir=reports/statistics/2026-12-26-context-service
python3 -B scripts/context_service.py --output calendar.json
python3 -B scripts/context_repair.py \
    --certificate reports/statistics/2026-12-26-context-expansion/expansion.json \
    --output repair.json
cmp calendar.json "$dir/calendar.json"
cmp repair.json "$dir/repair.json"
```

The check uses bounded byte ranges of the previous pinned revision.
Pass `--weights path/to/model.safetensors` for offline replay.
