# Does the pruning decision change when rounding is part of the target?

[Application group](../2026-12-27-pbqp-applications/README.md) ·
[FP32 masks and residuals](../2026-12-27-pbqp-mask-flow/README.md) ·
[Signed solver](../2026-12-27-pbqp-prune/README.md)

**Decision.** With fixed rounded weights, select which two positions to
retain using the discrepancy from the original layer. Propagating the
changed inputs through the residual branch lowers clipped decoder MSE by
10.79% [9.21, 12.29] against pruning first and rescaling the survivors,
and by 17.55% [16.32, 18.71] against rounding first. Dense W4 still
gives lower error. The controls in this experiment round to nearest.
They do not optimize the retained integers.

## Common payload and objective

Compress the same 30 residual-branch convolutions of TAESD3 as in the
FP32 experiment. The only other change is simulated A8 at their inputs.
Use a peak scale per image and layer with signed levels −127 to 127 on
the first convolution of each branch and unsigned levels 0 to 255 after
ReLU. Divide each output channel and kernel tap into 16 quartets of
consecutive input channels. Encode each block of 64 weights with one
binary16 peak scale and signed levels −3 to 3 (W3) or −7 to 7 (W4).
W3 stores four 3-bit integers per quartet. Sparse W4 stores two 4-bit
integers and two 2-bit positions. Both occupy 12 bits. Two words fit
in three bytes. The byte stream is decoded and checked bit for bit
against the planned values before running the network.

Each of the two packed formats uses 414,720 bytes of payload and
34,560 bytes of scales for 1,105,920 weights. The corresponding FP32
weights occupy 4,423,680 bytes. The dense W4 control has a **nominal**
587,520 bytes including scales and is simulated directly. These costs
exclude unchanged biases, the rest of the model and inference buffers.
Execution uses reconstructed FP32 tensors, so the results say nothing
about low-bit instruction speed.

For each output channel write X for the original patch matrix, Y for
the rounded patch matrix, w for the original weights and q for their
rounded values. Write d for the difference between the two skip inputs
when correcting a residual sum, zero elsewhere. For removed weights e,
the local error vector is r − Ye, where r = Yq − Xw + d. The quadratic
part uses YᵀY as before, while the linear part includes −2Yᵀr. The
driver verifies each selected row against a direct convolution before
the activation. Pair search is heuristic on this exact local objective.

## Validation

Calibrate on the eight fixed OpenCV images. Measure mean squared errors
on the same 100 BSDS500 validation crops as the preceding report. Columns
are in units of 10⁻⁶. Raw and clipped compare against the original
decoder. Reconstruction compares clipped pixels to the encoder input.

| Decision | Raw | Clipped | Reconstruction |
|---|---:|---:|---:|
| Original | 0 | 0 | 2904.38 |
| Dense W4, larger payload | 1133.37 | 1126.47 | 3055.53 |
| Dense W3 | 3208.10 | 3183.53 | 4001.26 |
| Wanda mask then W4 | 2679.67 | 2663.11 | 3665.91 |
| FP32 pair mask then W4 | 1798.22 | 1788.17 | 3063.42 |
| Same mask, scale from survivors | 1793.08 | 1782.17 | 3083.29 |
| Round first, fit to Yq | 1939.56 | 1928.37 | 3130.93 |
| Fit to Xw with rounded original inputs | 1660.20 | 1649.71 | 3064.91 |
| Fit to Xw with propagated inputs and skip correction | 1605.41 | 1589.90 | 2369.32 |

Propagation wins on 90/100 images against rescaling and 97/100 against
rounding first. The additional gain against fitting each layer to Xw
in isolation is 3.63% [2.22, 4.94], 68 wins. Intervals use 5,000 paired
image resamples. Lower reconstruction error than the original decoder
can coexist with higher deviation from its output. Neither is a
perceptual evaluation. The validation images have been reused during
method development. Hold out a separate test for any final comparison.

## Replay

[Run 52123515713](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52123515713)
at `6066e843be1d1a89a0453fce155b068764b1827b` ·
[Workflow](../../../.github/workflows/pavt-joint.yml) ·
[Driver](../../../scripts/pbqp_joint.py) · [Codecs](../../../scripts/pbqp_codecs.py).

[Per-image errors and paired comparisons](validation.json) ·
[Original reconstruction](reference_mse.json) · [Host](cpu.txt) ·
[Compiler](compiler.txt) · [Packages](environment.txt).
[Setup](setup_seconds.json) took 39.13, 43.98 and 44.21 seconds for
rounding first, independent targets and propagation on this host.
The other rows reuse previously computed masks or need no search.
These single observations include calibration replay and encoding.
They do not establish a timing rank. Each gzip file records the layer
stream hashes for the corresponding packed plan. The three fresh
searches also include the masks and row verification errors.
