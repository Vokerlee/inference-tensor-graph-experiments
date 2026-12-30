# WaveDiff generator

[Paper](https://arxiv.org/html/2211.16152v2) · [Code](https://github.com/VinAIResearch/WaveDiff/tree/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e) · [Detail storage](../../reports/statistics/2026-12-30-wavediff-storage/README.md)

## Which values stay live?

The [test commands](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/run.sh#L86-L137)
supply the generator type, current resolution and channel multipliers.
[Construction](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/test_wddgan.py#L33-L41)
uses current resolution. The [generator](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/score_sde/models/ncsnpp_generator_adagn.py#L715-L795)
patchifies before the first block. The ordinary feature stack starts
with one full-resolution feature. Each level saves one feature per
residual block and, except at the bottom, one downsampled feature
before the next channel change. With the frequency path enabled,
each downsampling block also pushes a triple of details, later
[popped in reverse](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/score_sde/models/ncsnpp_generator_adagn.py#L872-L879).

In the [wavelet block](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/score_sde/models/layerspp.py#L378-L405)
the selected triple is from the transformed feature after the first
convolution. The other downsampled path does not add a second triple
to this stack. The consumer uses three convolution groups. The
[helper](https://github.com/VinAIResearch/WaveDiff/blob/f1ad48bbc7a8bb95fc90f87e7811ac2513a4411e/score_sde/models/layers.py#L132-L138) passes that count to
the convolution. A high-band input can therefore be indexed as one
triple per channel and location without tying the filters.

## Evidence boundary

The study reconstructs shapes from pinned source and counts proposed
integer layouts for one sample, outside training. No checkpoint,
sample, trace of activation ranges or generation metrics was used.
CelebA 512 and 1024 share a 256-wide internal grid through different
patch sizes. Treat them as one storage geometry. The separate
four-band residual shortcut is outside this count.
