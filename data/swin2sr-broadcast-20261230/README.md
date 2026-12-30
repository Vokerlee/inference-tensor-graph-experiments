# Frozen test of input sharing before PixelShuffle

## Question

Can a single reduction per output lane deliver all spatial results in
two issues per site when the compiler may reassign lanes between issues?
Use the factor incidence test in [the checker](../../scripts/broadcast_width.py).
This check concerns an exact operator deadline in issues. There is no
task-quality, area, power or latency target.

## Instance and prediction

Use the [Swin2SR classical ×2 checkpoint](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64/tree/cee1c923c6a37361c6e5650b65dcf4be821e5d52)
and the single 64-input, 256-output, 3×3 convolution immediately before
PixelShuffle. Its four phases make the downstream reader order useful
and give twice as many readers as physical columns. Test all output
channels. Exclude padding by requiring the valid positions of any number
of independent 6×6 input blocks. Compare the 4×4 outputs before adding
bias, applying scales and moving entries to their high-resolution sites.

Use signed codes of magnitude at most seven. Round the weights per
output channel to nearest even at peak seven. Require exact integer
sums on the full input box. A single issue broadcasts 256 byte features
to 128 lanes. Each feature uses one input channel across arbitrary
positions. Features have rational values on unit probes. Each scalar
return serves one output channel with any linear spatial reconstruction
over the reals. No earlier mixing of input channels, extra activation
path, exchange of scalars across readers or data-dependent schedule.
An output can occupy multiple lanes in one issue. The split control
takes two directions of the 32-direction filtering program in each
issue on 128 columns, repeated for the second 128. Verify the signed
output range for two 16-bit residues modulo 65535 on each column.

Predict before reading the tensor that

1. both checkpoint-order panels individually need more than 256 slots
   for one issue per site,
2. the sum of widths required by any two panels covering all readers
   once exceeds 512, and
3. an incidence price over all messages still requires more than
   256 slots on average with arbitrary lane assignments at saturation.

Failure to certify a case leaves it open. It does not construct an
ordinary schedule. Report all three decisions and the effect of using
only irreducible full-size patterns in the first control. Stop on this
checkpoint. Do not select another bit width or model after inspecting it.

## Evidence

Fetch only the safetensors header and the identified weight range.
Keep the signed codes, source coordinates, hashes and integer
certificates. Regenerate the decisions independently of model access
using the saved codes. Check the pricing inequalities against all
integer ranks and the factorization against the full binary alphabet.
No model execution is necessary.
