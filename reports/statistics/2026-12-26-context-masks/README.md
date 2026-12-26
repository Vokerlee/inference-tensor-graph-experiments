# Sharing late corrections after input clipping

[Frozen test](https://github.com/Vokerlee/tensor-inference-experiments/blob/36a054b9f45e58f9a37ca59176c4b03fdf79e3a9/data/context-masks-20261226/README.md) ·
[Rank and arithmetic](masks.json) · [Service](retarget.json) ·
[Hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52007402963)

The [single-bias control](../2026-12-26-context-service/README.md)
failed when the input sum was clipped. Retain both trained W8
matrices, exact first accumulators and the same residual and
second projection. Change the input contract to explicit gated
activations and an independently supplied shift. The resulting
test illustrates a conditional architecture. It does not repair
every input in the previous replay. The weights were already used.

## Arithmetic and rank

Each of 64 public binary masks is used at 32 positions per owner.
Live bytes are 8 to 255. Inactive channels are zero. Add independent
integers in [-8,-1] to the 64 channels and clip to [0,255].
Each mask D then requires exactly the additive update Dg, with
elementwise multiplication. A channel at zero cannot become negative
and an active channel cannot cross the lower endpoint.

The horizontally concatenated two W8 output panels have determinant
61435 modulo 65537 in the certified row order. Thus all 128 columns
are independent over the reals. Each mask has 32 active entries.
Two different masks disagree in at least 32 coordinates. Within one
panel, subtracting two shift maps gives rank equal to that distance.
Across panels the rank equals the size of the support union, also
at least 32. No revised row order or modulus was needed.

One deterministic external shift and 4096 generated inputs give
1,048,576 matching first entries and 262,144 matching final entries
against direct byte clipping. A single uniform shift instead changes
262,018 final entries on this input. The rank certificate and
the algebraic identity apply to the whole declared domain.

## Why arbitrary early guesses do not eliminate retargeting

For each of 4096 first-layer packets on one site grant a menu of
at most 2^33 candidate vectors prepared before g is known. Allow
any reassignment within those menus after g arrives. For two
packets with different panel-mask labels to use the same additive
correction, the difference of the two shift maps must hit a
specified vector for some pair of predictions. With independent
uniform choices for g, each pair has probability at most 8^(-32)
by pivoting 32 coordinates. The union over all packet pairs and
prediction pairs has probability below 1/128. In particular
there is an input shift defeating all such cross-label sharing at
once, for every fixed preparation algorithm. This counting argument
uses the input contract, not random typicality of trained activations.

At most 32 packets therefore benefit per distinct free-add vector
on that shift. For m such vectors and r individually repaired
packets grant the competitor all corrections at no matrix cost.
Let t be the exclusive vector ticks per new bias beyond the first
after all overlap. The issue horizon is at least the maximum of

- 2048 for the second product,
- 6144 minus 32m minus r for both products,
- 4097 plus r plus t times max(0,m-1) for the vector path and
  last dependency.

The [service checker](../../../scripts/context_mask_service.py)
minimizes this relaxation. At fixed m the two variable bounds
cross once. More than 128 vectors cannot improve the relaxation.
This compares a single active bias with individual extra instructions
or recomputation. A packed operation correcting multiple packets in
one issue or a different accumulator contract would need a new test.

## Physical schedule

Before the reply retain 2048 first-panel products in 1 MiB.
Issue 64 correction products per panel at ticks 0 to 127, then
2048 unshifted second-panel products. Read each prepared row
and its indexed correction in one vector issue starting at tick
128. Complete the next matrix after both activated halves become
available. The correction table has 128 entries of 512 bytes
(64 KiB), with independent read and write and forwarding. Inputs
can already be grouped by mask, as in this replay. A different
order needs the labels, 1536 bytes per owner at six bits per row,
and matching first-use order for the correction products.
The extra products apply the real integer update to the same
weights. They need no new matrix arithmetic.

| Exclusive ticks per bias change | Relaxed lower bound | Grouped program | Peak queued packets |
|---:|---:|---:|---:|
| 0 | 4097 | 4225 | 2048 |
| 1 | 4159 | 4352 | 2048 |
| 2 | 4217 | 4479 | 2048 |
| 3 | 4271 | 4606 | 2106 |
| 8 | 4505 | 5241 | 2352 |

The indexed schedule realizes the first row. The same row is a
software control when ordinary bias changes overlap fully. With
three exclusive ticks per change a single active bias cannot
reach 4225 even with free regrouping. At one and two ticks the
bounds alone do not decide. Extra queue space was granted to
slower controls. Add the common 128-tick matrix drain to convert
issue horizon to completion. The previous bank and port
assumptions apply. The actual change cost, ability to hide early
issues and frequency of repeated masks on natural data are open.

## Replay

Python 3.12.16 standard library, from the repository root.

```sh
dir=reports/statistics/2026-12-26-context-masks
python3 -B scripts/context_mask_service.py --output retarget.json
python3 -B scripts/context_masks.py \
    --certificate reports/statistics/2026-12-26-context-expansion/expansion.json \
    --output masks.json
cmp retarget.json "$dir/retarget.json"
cmp masks.json "$dir/masks.json"
```

The [arithmetic check](../../../scripts/context_masks.py) accepts
`--weights path/to/model.safetensors` for offline use. The default
reads two small weight ranges and headers. No real device timing
or task-quality inference is made.
