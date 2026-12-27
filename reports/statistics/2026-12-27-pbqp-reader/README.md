# Use a fitted preview decoder without the training checkpoint

[Application map](../2026-12-27-pbqp-applications/README.md) ·
[File fitting](../2026-12-27-pbqp-repeated/README.md) ·
[Preview quality](../2026-12-27-pbqp-third/README.md)

## Result

Two decoders × four policies produced eight standalone weight files,
each 524,108 bytes. For every file, a separate Python process without
the original checkpoints in its input directory read one latent tensor
and wrote a PNG. Every decoded RGB byte matched the independently
prepared integer execution path. The file supplies the weights. The
pinned architecture definition, reader, PyTorch and native library
are separate dependencies. The file does not bound peak memory.

## Reproduce from the experiments repository root

Use the [tested setup](https://github.com/Vokerlee/tensor-inference-experiments/blob/b2b8db65851443be487374f66ab9a098c702c385/.github/workflows/pavt-reader.yml)
for the pinned model, OpenCV examples, CPU dependencies and engine.
The workflow checks out the matching engine revision under `engine`.
A recursive checkout supplies it under `deps/tensor-inference-engine`.
With those inputs in `inputs/`, compile for the local x86 host:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cxx=(g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror)
inc=-Ideps/tensor-inference-engine/include
"${cxx[@]}" -ffp-contract=off -fopenmp "$inc" scripts/pbqp_quartet.cpp -o solve
"${cxx[@]}" -ffp-contract=off -fopenmp "$inc" -fPIC -shared scripts/pbqp_quartet.cpp -o libquartet.so
"${cxx[@]}" -fopenmp -fPIC -shared scripts/pbqp_recombine.cpp -o orders.so
flags=(-DFULL_PACKET_TABLE)
if grep -qw avx512_vnni /proc/cpuinfo; then flags+=(-DWIDE_KERNEL); fi
"${cxx[@]}" "${flags[@]}" -fPIC -shared "$inc" scripts/pbqp_filter_runtime.cpp -o packet.so
```

Fit the exact recombination policy once, then decode a user-supplied
`latent.npy`. Use a fresh file name for each output. The tensor is a
raw FP16 or FP32 NumPy array of shape (16,64,64) or (1,16,64,64)
in the expected convention of the named decoder.

```bash
python -B scripts/pbqp_preview.py fit --policy orders --model taef1 \
    --library ./libquartet.so --guide-library ./orders.so --inputs inputs \
    --file orders.bin --threads 4
mkdir -p reader
cp inputs/taesd.py reader/
python -B scripts/pbqp_preview.py preview --model taef1 --file orders.bin \
    --inputs reader --latent latent.npy --image preview.png \
    --native-library ./packet.so --threads 4
```

The example uses [concurrent order generation](../2026-12-27-pbqp-parallel/README.md).
Replace `--library ./libquartet.so` with `--solver ./solve` to run the
sequential executable route with extra diagnostics. Each route is
checked against the other before running the native reader.

The reader verifies the architecture hash against the repository
manifest. It needs neither the fitting executable nor the guide.
The native path expands weights and prepares the packed convolutions
on first use. Removing `--native-library` selects a floating-point
execution path with different activation arithmetic. For `switches`
or `upgrades` use `--solver ./solve` instead of `--library` and omit `--guide-library`. For
`mixed` use the shared quartet library built in the workflow.

## Fit to the intended generator

For the orders policy, put the pinned `taesd.py` and
`taef1_decoder.pth` in `decoder/`. An encoder and calibration photos
are unnecessary when the generator can supply the input tensors.
Save eight representative decoder inputs as a finite FP16 or FP32
NumPy array of shape (8,16,64,64), or supply the central crops
(8,16,16,16). Keep the evaluation inputs separate.

```bash
python -B scripts/pbqp_preview.py fit --policy orders --model taef1 \
    --search pairs --calibration-latents calibration.npy --inputs decoder \
    --library ./libquartet.so --guide-library ./orders.so \
    --file pairs.bin --threads 4
```

Use `--search descent` for one-position moves, `pairs` for up to
two positions or `exact` for the minimum of each integer row objective.
Pass the resulting file to the preview command above. Compare
decoded images on held-out generator inputs before choosing the file.
The [fourth shard](../2026-12-27-pbqp-domain/README.md) shows why.

In the [standalone test](https://github.com/Vokerlee/tensor-inference-experiments/blob/e202e313daae8be4d9a027d409959471f11d9ce3/.github/workflows/pavt-latent-cli.yml)
each mode produced the same bytes as its own diagnostic writer.
The eight pilot inputs came from FLUX.1-schnell. Full FP16 inputs
for exact and single moves and cropped FP32 inputs for pairs yielded
the same fitting input digest. A new process produced a 512 × 512
RGB PNG from each file on a ninth input. The three policies wrote
different files. This checks usability, not their quality ordering.
[Records](latents/cli.json) · [Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52163936510).

## Select among already fitted files

Use another eight raw latents for validation, disjoint from fitting
and evaluation. The [file selection example](../2026-12-27-pbqp-prospective/README.md)
checks this command against a separate process and evaluates the
decision on 120 other inputs. For example, to choose between two files:

```bash
python -B scripts/pbqp_select_preview.py --model taef1 --inputs decoder \
    --latents validation.npy --native-library ./packet.so --threads 4 \
    pairs.bin orders.bin
```

The `picked` field identifies the file minimizing disagreement with the
original FP32 decoder. A lower value need not imply better images on
new inputs. Take only the chosen file to the preview step.

## What was checked

The [test](../../../scripts/pbqp_cli_check.py) creates a latent by
encoding the center crop of OpenCV building.jpg at 512 × 512. This
is a functional fixture, not a held-out accuracy test. The separate
native reader must reproduce the checked native path's RGB digest.
Reopen the PNG and check every pixel. Also compare the raw outputs
during seven alternating randomized warm trials after one initial call.
The native path must match exactly and release all 33 source convolution
modules. The floating-point reader is a timing and difference control.

| Model and host | Policy | Load through first output, ms | Warm native, ms | Warm float, ms |
|---|---|---:|---:|---:|
| TAESD3, EPYC 7763 | Mixed | 727 | 656 | 1537 |
| | Switches | 765 | 665 | 1540 |
| | Upgrades | 739 | 658 | 1541 |
| | Orders | 751 | 667 | 1537 |
| TAEF1, Xeon 8573C | Mixed | 444 | 376 | 1174 |
| | Switches | 458 | 377 | 1234 |
| | Upgrades | 454 | 374 | 1198 |
| | Orders | 465 | 381 | 1202 |

Timings use four threads in the profiling process. The initial native
call includes reading, expansion, packing and decoding. It excludes
interpreter startup, imports and PNG writing. Warm entries are medians
on the same image. Do not extrapolate throughput or compare the two
processors here. For TAEF1, the orders file digest differs across this
run, the matched timing and the third-shard study.

[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52157860983) ·
[CLI](../../../scripts/pbqp_preview.py) · [TAESD3](taesd3/cli.json) ·
[TAEF1](taef1/cli.json).
