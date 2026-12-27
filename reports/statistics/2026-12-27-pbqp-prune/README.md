# Which PBQP decisions help when pruning decoder outputs to 2:4?

[Applications](../2026-12-27-pbqp-applications/README.md) ·
[Earlier precision experiment](../2026-12-27-pbqp-channels/README.md) ·
[Signed pair primitive](https://github.com/Vokerlee/tensor-inference-engine/blob/aeec047f6dbcf5dc37f9b160f74181121912b6f7/docs/signed-pair.md).

**Decision.** Model the actual quadratic interactions when selecting
masks for a frozen output convolution. The pair solver reduces the
test MSE by 19.9–44.6% against a weight-times-activation criterion.
A restarted single-site solver does slightly better on all four
decoders, at higher search cost in this comparison. Encoding the
interaction with nine entries instead of 36 saves table space.
The smaller encoding alone does not ensure faster search. The
experiments measure mask selection and output error, not sparse
inference speed or human judgments of image quality.

## Why the quadratic model is exact at this boundary

The last spatial convolution has 64 input channels and a 3 by 3
window. Flatten its patches in tap-major order, with channels contiguous.
Let H be the mean of x xᵀ over all patches x. For one output channel
let w be its frozen 576-vector of weights. Remove two coefficients in
each consecutive group of four. A mask indicates which weights are
**removed**. The bias and every surviving weight stay unchanged.

Write e for the vector of removed coefficients, padded with zeros at
retained positions. The pre-clipping mean squared output change is
eᵀHe exactly in real arithmetic. Each of the 144 quartets is a PBQP
vertex with six possible labels. The six within-quartet costs come
from the diagonal block of H. Each of 10,296 unordered edges carries
the cross term 2 eᵢᵀ Hᵢⱼ eⱼ. Distinct output channels give independent
graphs. A subsequent permutation of the spatial phases preserves MSE.
Clipping can change the ranking and is measured separately.

### Complementary masks

Each pair of complementary deletion vectors is symmetric about wᵢ/2.
With labels in lexicographic order (01, 02, 03, 12, 13, 23), label
5−a is the complement of a. Store only three directions, namely the
first three deletion vectors minus wᵢ/2. Embed each direction dᵢₐ in
the full vector. If sᵢ is the chosen sign and c = w/2, then

    e = c + sum_i s_i d_ia
    eᵀHe = cᵀHc + sum_i (d_iaᵀH d_ia + 2 s_i d_iaᵀHc)
                + sum_{i<j} 2 s_i s_j d_iaᵀH d_jb .

An edge therefore needs nine signed coefficients instead of 36 explicit
entries. This reduction is specific to the centered bilinear model.
It does not apply to a general 6 by 6 PBQP table. The unary storage
remains six scalars, and graph indices and non-table buffers are unchanged.

Fix all vertices except i and j and absorb their incident contributions
in two unary fields h and k. For a selected direction pair a, b and sign
product p, the remaining sign costs are s(hₐ+p k_b)+p J_ab.
Minimizing over s gives p J_ab−|hₐ+p k_b|. Testing both values of p
examines all four sign pairs without explicitly constructing them.
The sign of the combined field recovers a minimizing left sign. On ties
the lower label wins. This gives the exact best joint update at fixed
other labels. Repeating improving updates until none exists guarantees
local optimality for all one- and two-vertex changes only.

## Development comparison

Solve the floating-point graph from three initial plans. Magnitude
drops the two smallest absolute weights. The Wanda criterion drops the
two smallest products of absolute weight and RMS input activation
within a quartet, equivalent to using the activation norm here.
Isolated selection minimizes each within-quartet quadratic cost alone.
Single-site descent sweeps all 144 vertices until no improvement.
Pair descent starts with the same sweeps, chooses the largest simultaneous
improvement among every pair and resumes single-site sweeps. Both
methods return the best of three runs under the complete objective.

We use the [Wanda criterion](https://arxiv.org/abs/2306.11695) as a
mask-only control. [SparseGPT](https://proceedings.mlr.press/v202/frantar23a.html)
can change the retained weights and represents a different intervention.
No comparison here establishes superiority over weight reconstruction,
channel permutations, retraining or all sparse inference methods.

On eight calibration images every chosen graph cost agreed with a direct
double-precision convolution before clipping. At test time the weights and
masks are frozen. The table gives clipped output MSE against the original
decoder in units of 10⁻⁶ across 100 BSDS500 validation images.

| Decoder | Magnitude | Wanda | Isolated | Single | Pair | Pair vs single, % [95%] |
|---|---:|---:|---:|---:|---:|---|
| [TAESD3](validation/taesd3.json) | 242.56 | 75.18 | 76.18 | 59.13 | 58.22 | 1.54 [0.92, 2.02] |
| [TAEF1](validation/taef1.json) | 162.33 | 40.33 | 40.47 | 32.51 | 32.66 | −0.46 [−0.74, −0.23] |
| [TAEQI2_1](validation/taeqi2_1.json) | 1233.88 | 222.50 | 217.15 | 135.94 | 127.26 | 6.38 [4.08, 8.52] |
| [TAESANA](validation/taesana.json) | 498.28 | 48.49 | 52.18 | 41.27 | 33.66 | 18.44 [14.72, 21.68] |

Positive means lower MSE for pair descent. The TAEQI2_1 readout has 16
rows before pixel shuffle. Its four spatial phases per output channel
are accounted for separately. The input has an opaque alpha channel.
The other models have three rows each. All images are center-cropped
and resized to 128 by 128 with the common input routine.
These measurements prompted a stronger restarted descent control and
a disjoint confirmation set. The NumPy pair search was slower than
single-site descent. The table cannot establish a time advantage.

[Development driver](../../../scripts/pbqp_prune_eval.py) ·
[Floating reference](../../../scripts/pbqp_prune.py) ·
[Workflow](../../../.github/workflows/pavt-prune.yml) ·
[Run 52118892538](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52118892538)
at `f3b5cc430ae49fedc174480a86d1f63242714159`.

## Confirmation on a disjoint split

We froze the new controls before opening the 200 BSDS500 test images.
Use the same eight calibration images, weight files and validation
exclusion hashes as before. The test hashes and image order are
[recorded here](test/test.json). Round each base, field and interaction
coefficient to the nearest multiple of 2⁻⁴³. For any assignment
144 base terms, 144 field terms and 10,296 pair entries contribute.
The coefficient perturbation of a cost excluding its constant is at
most 10,584 × 2⁻⁴⁴. Compute in signed 64-bit arithmetic with bounded
input. Check all selected costs against actual convolutions.
The test rows record the scores at full precision as well.

The restart control runs the three initial selections under the
original order and 15 pseudorandom permutations. The pair solver
keeps just the three original starts. Report the resulting costs and
durations separately. Neither run is an equal-time contest.

| Model | Magnitude | Wanda | Single | Restart | Pair | Pair vs Wanda, % [95%] | Pair vs restart, % [95%] |
|---|---:|---:|---:|---:|---:|---|---|
| [TAESD3](test/taesd3.json) | 278.72 | 77.53 | 60.42 | 59.36 | 59.76 | 22.92 [20.85, 25.16] | −0.67 [−1.83, 0.33] |
| [TAEF1](test/taef1.json) | 184.12 | 42.19 | 33.62 | 33.51 | 33.79 | 19.92 [18.83, 21.02] | −0.85 [−1.54, −0.22] |
| [TAEQI2_1](test/taeqi2_1.json) | 1244.53 | 235.91 | 141.80 | 129.70 | 130.67 | 44.61 [42.83, 46.35] | −0.75 [−1.45, −0.02] |
| [TAESANA](test/taesana.json) | 779.65 | 61.09 | 50.05 | 39.67 | 39.87 | 34.74 [30.97, 38.51] | −0.51 [−0.80, −0.21] |

All MSE entries are in units of 10⁻⁶ after clipping. Intervals use
5,000 paired image resamples of the relative decrease in mean MSE.
Per-image errors, wins, losses, separate positive and negative sums,
raw and RGB-only errors, masks and charges are in the linked files.
The four networks share the same images. No pooled independent
sample of 800 images is assumed.

## Solver and placement controls

For timing, process all 25 graphs as one offline workload. Each
graph has one output channel. Workers take entire graphs dynamically.
Time starts with the graphs and relevant lookups resident in memory,
and ends with all solutions available. On AMD EPYC 9V74, after one
warm-up and 15 shuffled rounds, median elapsed milliseconds were

| Method | One thread | Four threads |
|---|---:|---:|
| Single, three starts | 9.85 | 3.87 |
| Single, 48 starts | 102.13 | 49.63 |
| Pair, expanded edge scan | 73.95 | 34.67 |
| Pair, signed edge scan | 88.59 | 43.58 |

The paired one-to-four ratio for signed search was 2.03 [1.97, 2.06].
The expanded and signed scans agree in chosen labels, costs, sweep
counts and joint moves. Both use the same signed fields for single
updates. This isolates the pair scan. The benchmark keeps both
representations for checking, including transposed blocks. The
fourfold coefficient ratio is not a reduction in measured process
memory. Building the four activation moments took about 4.9 seconds,
much longer than graph optimization. Capture, preprocessing and
process startup are excluded from the timing table.

The [original timing](legacy/timing.json) had an apparent parallel
ratio of 0.99. We excluded it from parallel claims. An
[explicit placement audit](affinity/placement.json) on EPYC 9V45
found four workers bound to CPU 0 by the parent after calibration.
On identical graphs the paired ratio was 0.992 [0.989, 1.002] with
the inherited mask and 2.129 [2.114, 2.170] with CPUs 0, 1, 2 and 3.
All plan hashes matched within this audit. Across captures, the raw
integer hashes can differ. The first and corrected test runs differ
on one TAEQI2_1 row for each of the restart and pair methods.
The largest change in mean clipped MSE across these runs was below
2.4 × 10⁻¹¹. Keep [original outputs](legacy/) separate from the
[corrected run](test/).

## Screening simultaneous changes

After single-site descent, let gᵢ be the smallest cost increase
when changing label i alone. Let Mᵢⱼ be the largest absolute signed
edge coefficient. The joint change is the sum of two single changes
plus a mixed difference of four edge entries. It is at least

    gᵢ + gⱼ − 4 Mᵢⱼ.

The bound applies to changes of both endpoints. A change at just one
endpoint cannot improve at this stage. Skip the pair if this lower
bound cannot beat the best change so far. The first pair wins a tie
under a fixed traversal order. The screen does not alter the accepted
moves in the checked cases. Widths are precomputed and stored separately.

An [additional matched run](screen/placement.json) on EPYC 9V45 tested
all implementations on the same cores. For four workers the original
expanded scan took 29.73 ms. Accessing a signed block in one orientation
alone took 37.47 ms. Adding the bound gave 24.68 ms, a paired factor
of 1.516 [1.507, 1.521] against the same traversal without the bound.
The screened expanded scan took 25.17 ms. Its ratio to screened signed
was 1.007 [0.993, 1.027]. The signed screen achieved a 2.405
[2.371, 2.476] paired factor going from one to four workers. These
are application-specific CPU measurements with no GPU execution.

## Replay and provenance

- [Integer experiment](../../../.github/workflows/pavt-signed.yml) ·
  [implementation](../../../scripts/pbqp_signed.cpp) ·
  [data and evaluation](../../../scripts/pbqp_signed.py).
  [Original run 52120282051](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52120282051)
  at `6fbbe430559de422565196b073ade77515560296`.
  [Corrected run 52121551168](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52121551168)
  at `cb18983c7adffeaaf6f0dc641a1aa8f296d7f17f`.
- [Placement workflow](../../../.github/workflows/pavt-placement.yml) ·
  [controls](../../../scripts/pbqp_placement.py).
  [Original audit 52121309443](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52121309443)
  at `1c39b7ced3034bd3e0530d18e67084bec3477d47`.
  [Screen comparison 52121770066](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52121770066)
  at `63622af2a6a89e73501ecd4dc88b165e1cd61162`.
- Host, package and compiler manifests accompany the respective runs.
  No model weights, training data or serialized graph binaries are
  needed in the archive. Regenerate graphs from the pinned input files.
