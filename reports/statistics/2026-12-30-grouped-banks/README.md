# Grouped access to one trained bank or a common program across banks

[Predictions frozen before execution](../../../data/grouped-banks-20261230/README.md) ·
[Checker](../../../scripts/verify_grouped_banks.py) ·
[Full result](grouped-banks.json)

## Decision

Both predictions pass. The [conditioned image](../2026-12-30-conditioned-image/README.md)
had an issue comparison requiring a program valid for arbitrary
taps. The new check identifies two less restrictive access conditions
on the same [W4 codes](../2026-12-27-dense-operands/README.md).
The [earlier individual-channel study](../2026-12-30-tolerant-rank/README.md)
used one channel and a different receiver with one code of slack.
Here the signs and values of the final byte must match exactly.

| Input program assumption | Matrix shape, rows by columns | Tests | Full column rank | Minimum rank |
|---|---:|---:|---:|---:|
| One of five SDXL banks, 14 cyclic neighbors | 128 by 126 | 640 | 640 | 126 |
| One of five SD 1.5 banks, 14 cyclic neighbors | 128 by 126 | 640 | 640 | 126 |
| Fixed input fields and spatial inverse, omit any one bank | 1,152 by 1,152 | 10 | 10 | 1,152 |

The first result permits a compiler to specialize to one bank and use
nonlinear functions of a single coded window, its scale and one
group in a fixed partition into consecutive groups of at most 14.
Every smaller interval is a subset of a tested independent interval.
The second allows all channels at once if the fields and decoding
directions stay fixed across the selected banks. The matrix weights
can differ. Stacking the observations is a proof device. Inference
still invokes one bank at a time. This does not describe the original
model execution or require fusing its layers.

## Controls and scope

With one bank and 15 channels there are 135 columns but only 128 rows.
With eight banks there are only 1,024 rows for the 1,152 columns.
These dimension controls fail by construction. A singular two-column
fixture checks rejection. An independent permutation fixture and a
matrix requiring a second modulus check the positive paths.

The modular elimination uses invertible pivots, so a full-rank result
certifies a nonzero integer minor. All actual tests succeeded with
the first modulus 65,521. The second modulus was used only by the
controls. Each preconditioning value from −4,256 to 4,256 has two
reachable half ties with opposite rounding directions and no saturation.
All 8,513 integer cases passed. The sparse inputs giving this bound
are specified in the prediction record.

These checks use known filters in a new observation test. The
labels development and transfer retain their original meaning.
There is no held-out quality claim. The earlier timetable applies
only to the same designed local quantizer, conditioning input and
byte reader. No activations, perceptual scores or hardware runtimes
are measured. Reopen for a different filter repertoire or a
different compiler access rule. A failed rank test alone would
not prove a cheaper implementation.

## Reproduce

Use Python 3.12.16 and the NumPy version in
[requirements](../../../requirements.txt). The reader reuses the
existing pinned range requests and verifies header, tensor and
integer code digests. Both source checkpoints must permit byte
ranges. No full model or weight cache is required.

```sh
python -B scripts/verify_grouped_banks.py
cmp grouped-banks.json reports/statistics/2026-12-30-grouped-banks/grouped-banks.json
```

[Hosted run](https://github.com/Vokerlee/inference-tensor-graph-experiments/actions/runs/52777784512) ·
[Frozen input checksums](../2026-12-27-dense-operands/dense-operands.json)
