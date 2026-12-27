# Is an exact distortion model enough to choose channel precision?

[Applications](../2026-12-27-pbqp-applications/README.md) · [Earlier held-out budget test](../2026-12-27-pbqp-kodak/README.md) · [Run 52109190401](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52109190401)

**Decision.** For the two tested readouts, keep the single-change ranking as
a control. Exact optimization does not fix a small calibration sample.
This isolates sampling effects from the nonlinearity of a whole decoder.

## Change of graph

Keep the pretrained reconstruction path through the input of the last
64-to-3 convolution. For each of 32 consecutive pairs of nonnegative input
channels, choose unsigned A4 or A8 with a per-image, per-pair peak.
The pre-clipping RGB residual against the floating readout is exactly
`e + sum_i x_i d_i`, where e is the A8 residual and d_i is the convolution of
the A4-minus-A8 input restricted to pair i. The bias cancels. Its squared
norm divided by the number of entries has unary terms
`(2 e·d_i + d_i·d_i)/N` and pair terms `2 d_i·d_j/N`.
This identity holds for any fixed batch before clipping, in real arithmetic.
The readout is evaluated in double precision. For each selected plan the
direct convolution and composed error agree within 1e-10 per output.
The integer search minimizes coefficients rounded after scaling by 1e12.
All 33 cardinalities are checked against enumeration of 2^32 assignments.
This is a numerical experiment without packed execution or speed claims.

## Transfer

Choose once on eight OpenCV images. Evaluate the same plans on the
100 validation images of BSDS500. The first attempted BSDS300 download
was unavailable before testing. The replacement split, checksums and
metric are fixed in the [workflow](../../../.github/workflows/pavt-channels.yml)
and [input manifest](test.json). Report clipped RGB MSE against the
floating reconstruction in units of 1e-9, lower is better.

| Readout | A4 pairs | Single changes | Isolated energies | Best exchange descent | Exact |
|---|---:|---:|---:|---:|---:|
| TAESD | 8 | 191.8 | 227.3 | 227.3 | 227.3 |
| TAESD | 16 | 647.9 | 647.9 | 647.9 | 647.9 |
| TAESD | 24 | 1701.9 | 1701.9 | 1701.9 | 1701.9 |
| TAESDXL | 8 | 200.0 | 200.0 | 222.5 | 222.5 |
| TAESDXL | 16 | 692.1 | 692.1 | 692.1 | 692.1 |
| TAESDXL | 24 | 1477.5 | 1477.5 | 1477.5 | 1477.5 |

At eight pairs, the exact plan loses to single changes on 93 and 54
images. The increase in mean error is 18.53% and 11.21% (paired image
bootstrap, 5000 resamples, 95% percentile intervals [13.09, 24.67] and
[5.27, 18.67] percent). The same direction holds before clipping.
Absolute differences are small. These intervals condition on the
two fixed plans, models and split.

**Sensitivity check after observing the result.** Hold both competing
plans fixed. In TAESD, replacing pair 26 by 8 saves 1.47e-10 mean raw
MSE on calibration. The gain on butterfly.jpg alone is 6.01e-8, greater
than the sum of all eight gains. Omitting that image reverses the order.
In TAESDXL, replacing 21 by 15 saves 5.11e-11 on average, while graf1.png
alone contributes 3.27e-8 and its omission likewise reverses the order.
Pair IDs start at zero. This is a fixed-plan comparison, not retraining
or re-optimizing on seven images. No plan is retuned on BSDS500.

## Replay

[Readout and measurement](../../../scripts/pbqp_channels.py) ·
[Search and controls](../../../scripts/pbqp_channel_search.py) ·
[TAESD](taesd.json) · [TAESDXL](taesdxl.json) · [Host](cpu.txt).
Use revision `07a4814b17ff08306c16cb49684275f0c945a6f1`. Each model file
contains the Gram matrix, isolated scores, integer frontier, masks and
per-image raw and clipped errors. Exchange descent starts from the single
ranking and tries every one-for-one swap until none reduces the score.
