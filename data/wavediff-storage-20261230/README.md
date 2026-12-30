# WaveDiff detail stack at the last push

[Source revision](https://github.com/VinAIResearch/WaveDiff/tree/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e)
and [record theorem](https://github.com/Vokerlee/edge-ai-inference-codesign-phd/blob/62a0fb62/notes/core/how-many-bits-must-cross-a-haar-detail-skip.pdf).

## Prediction and scope

Start a separate comparison of generator skip storage. Use every
test command in run.sh that selects the wavelet generator and
frequency path. Count one sample, no recomputation, one retained
triple of Haar details per input channel and downsampled location.
Charge a 16-bit scale for each 64 triples sharing the same spatial
site. This is a proposed format, chosen because 64 two-by-two
blocks contain two 128-element vectors per row pair. No numerical
checkpoint, inference or quality measurements enter this test.

Use a 2 MiB reservation from a 64 MiB pool. This is a sensitivity
point with a named competing allocation, not an assertion that the
model has only 2 MiB available. Report other ordinary skip values
coexisting at the bottleneck and count a separate 16-bit scenario
for them. Do not equate this subset with the peak of the entire model.

The 512 and 1024 image settings should have the same internal
geometry, not two independent confirmations. Predict that twelve
bits per triple overflow either reservation at this geometry.
Eleven bits should fit with 256-byte alignment per level, fail
with separate alignment of every row or pair of rows, and fit in
strips of four rows. A 21-bit pair should also fit under single-row
alignment. Check the threshold when a row, not a strip, must be
read independently. Include a control where the scale header is
already present elsewhere. Charge packed payload and explicit
padding, not assumed extra cycles.

## Fixed controls

The main comparison preserves exactly the labels of three uniform
four-bit midpoint grids with inward ties. Compare the same labels as
three independent fields, an index into the legal triples, a paired
index and a radix-packed 64-triple word. Check all legal indices
and ordered pairs. Separately count symmetric four-bit grids with
inward and even ties. Never compare their bit costs as if the
underlying quantized activations were identical.

A 256-byte unit is the alignment and transfer granule of this model.
For each layout count full-scan reads and reads with row restarts
and no shared boundary unit retained. Count records that cross a
unit. Include an explicit cost for a small inverse table if that
table shares the same reservation. A streaming decoder, per-bank
timing, quality of the base quantization and the other live buffers
remain separate. Withdraw any claim that a wider decoder is needed
if an allowed software layout meets the same capacity and access
contract.
