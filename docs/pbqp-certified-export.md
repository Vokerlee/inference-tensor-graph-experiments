# Fit a decoder with a rounding audit

The [writer](../scripts/pbqp_certified_export.py) takes an upstream
TAESD3 or TAEF1 checkpoint, selects one label at each of nine kernel
positions and writes a 524,108-byte decoder. The labels control only
file preparation. The [reader](../scripts/pbqp_preview.py) does not
solve graphs or require the original weights.

## Run

Use the repository root, an initialized engine submodule and an empty
output location. The [workflow](../.github/workflows/pbqp-audit.yml)
specifies the upstream revisions, image list, compiler flags and pinned
CPU packages. Put `taesd.py`, both checkpoint files for the model and
the eight listed OpenCV images under `inputs/`. The loader checks their
digests before importing the architecture. Use a trusted checkout.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared \
    -Ideps/tensor-inference-engine/include scripts/pbqp_quartet.cpp -o libquartet.so
g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -fPIC -shared \
    scripts/pbqp_pivot.cpp -o orders.so
python -B scripts/pbqp_certified_export.py inputs out taef1
```

The writer loads both local libraries, uses four workers, verifies the
prices of selected labels, checks a small domain by enumeration and
requires identical calibration outputs after reload. For a compatible
float16 or float32 NumPy latent of shape `(16, 64, 64)`, use

```sh
python -B scripts/pbqp_preview.py preview --inputs inputs --model taef1 \
    --file out/taef1.bin --latent latent.npy --image preview.png
```

## Read the audit

Each array in `out/audit.json` has 64 entries per layer in output channel
order. Differences are in integer table units. Positive `vs_intact`,
`vs_single` or `vs_pairs` means the exact solution improves on that
control at identical inputs, without refitting downstream layers.
These are local costs. They do not measure final image quality.

A changed label can affect its unary entry and one entry per incident pair. Two selections that read the same entry incur the same
rounding perturbation there. For each changed lookup the difference
can move by at most one unit when each entry moves by at most half.
Subtract one from all alternative lookups, leave those matching the
winner unchanged and solve this modified PBQP once more. This computes
the largest possible excess of the chosen row over any competitor.
The bound is attained in the interval model by increasing all incumbent
lookups by half and decreasing the others by half.

- `label_loss` treats every alternative as distinct.
- `code_loss` shares a lookup between identical integer vectors at the
  same position. For a pair, both endpoint vectors must match.

Zero loss certifies continued optimality, allowing ties. A positive
value identifies sensitivity under independent entry perturbations.
The test does not bound errors in computing the original floating-point
statistics, calibration drift, or the effect of replacing later layers.
Audit time includes extra solves. Do not compare this command's wall
time with the [unaudited export benchmark](../reports/statistics/2026-12-28-pbqp-export/README.md).
