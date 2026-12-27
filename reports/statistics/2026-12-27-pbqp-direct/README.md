# Complete export from calibrated inputs and checkpoint-free replay

[Code selection](../2026-12-27-pbqp-tree/README.md) ·
[Generated inputs](../2026-12-27-pbqp-generated/README.md) ·
[Applications](../2026-12-27-pbqp-applications/README.md)

## Result

Replacing per-layer child processes with a direct CPU interface makes
it possible to compare whole exports at identical bytes. The fast search
had a large effect on code selection and a small effect on the time
from calibration latents to a finished file. Most of the time was
outside the search. No GPU work was involved.

| Checkpoint and CPU | Four-thread method | Selection ms | Factors ms | Export s | With reload s |
|---|---|---:|---:|---:|---:|
| TAESD3, EPYC 9V45 | Enumerate | 422.86 | 335.81 | 13.882 | 14.340 |
| | Conditional | 179.52 | 330.25 | 13.670 | 14.118 |
| | Prefix bound | 41.46 | 329.41 | 13.633 | 14.095 |
| TAEF1, EPYC 7763 | Enumerate | 704.57 | 562.10 | 20.755 | 21.391 |
| | Conditional | 316.62 | 561.79 | 20.452 | 21.142 |
| | Prefix bound | 71.61 | 554.89 | 20.120 | 20.706 |

Each value is a median of five shuffled complete passes after one
warm-up per method. Times are nested, not additive. Selection includes
the Python interface and the four workers. Export begins after model
loading and calibration encoding. It includes scales, patch statistics,
factor preparation, independent checks at each layer, recomputation
of the decoder and writing the 524,108-byte file. With reload also
includes the checksum, rebuilding the decoder and comparing its output
with the fitted model.

Against enumeration the median paired time ratio for selection was
10.15 and 9.72, but for export only 1.018 and 1.027. The bounded method
finished before enumeration in five of five paired exports on each
host. Against the 433-trial update the paired export ratios were
0.995 and 1.022 with one and four wins respectively. This small
sample does not establish a consistent full-export gain over that
control. Do not compare absolute times against other hosted jobs.

## From file to pixels

Each trial produced exactly the same bytes as every other trial for
that model and host. We fed the original encoder a 512 × 512 crop of
the OpenCV building sample. This is a functional check only. In a
fresh process, with only the pinned architecture source in the inputs
directory, the reader loaded the file and produced a lossless PNG.
Every RGB byte matched the in-process reference. The reader runs
the reference path, expanding compressed weights to FP32 and rounding
activations. It does not need the C++ library, original checkpoints
or a running fitting process. It is not the timed oneDNN path.

## Reproduction

[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/aceb520214bf0d5dd58672dbd7d25ef39baa9b18/.github/workflows/pavt-direct.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52140102602) ·
[Direct interface](../../../scripts/pbqp_direct.py) ·
[Benchmark](../../../scripts/pbqp_export_benchmark.py) ·
[Command](../../../scripts/pbqp_preview.py) ·
[TAESD3](taesd3/direct.json) · [TAEF1](taef1/direct.json).

To repeat the timed study use the workflow. For an individual export
use its pinned source, engine revision, compiler flags, dependencies
and eight OpenCV images. The input directory should also hold taesd.py
and the encoder and decoder checkpoints for the chosen model. The
[manifest](../2026-12-27-pbqp-sat/capture/manifest.json) pins their
contents. From the experiment repository with the engine submodule
initialized, the commands for TAEF1 are

```sh
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared \
    -Ideps/tensor-inference-engine/include scripts/pbqp_quartet.cpp -o libquartet.so
python -B scripts/pbqp_preview.py fit --inputs inputs --model taef1 \
    --library libquartet.so --file preview.bin
python -B scripts/pbqp_preview.py preview --inputs inputs --model taef1 \
    --file preview.bin --latent sample.npy --image preview.png
```

Supply one unscaled decoder input in NumPy format, float16 or float32,
with shape (16,64,64) or (1,16,64,64). Use a tensor in the coordinate
system expected by the decoder. The commands refuse existing outputs.
The benchmark exercises the export function and invokes the preview
command in a child. Only numeric results and configuration are retained.
