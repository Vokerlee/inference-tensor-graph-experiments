# Paired return and a complete spatial path

Re-use the [fixed integer target and filter hashes](../../reports/statistics/2026-12-27-winograd-carry/README.md)
of all five layers. This is a stronger control on the same weights,
not independent network transfer. The spatial result must agree
exactly before rescaling. No activations are sampled from the model.

## Arithmetic boundary

Keep signed byte inputs, peaks 13, 15, 16, 16, 14 in layer order,
weight peak seven and 16-bit spatial answers. Charge a pair of
128-wide product reductions and return two 16-bit words per channel
per issue. Test an early addition and subtraction within a pair
before the return. For the two interior pairs, consume one row
at a time. For each column after this first inverse the two
integers r,s have the same parity.

- Unconditionally store low r and carry its high bit forward.
  Send s shifted by one, folding the retained bit into its top
  bit. Total persistent state is two bits per tile and output.
  Test all residues on a small complete domain, including the
  failure of suppressing the state. Compare ordinary direct,
  eleven-issue shared-tap, split and an odd arithmetic path.
- If either row fits a signed 16-bit word for every patch,
  store that value and drop the duplicate parity from the other.
  A choice of row per filter is allowed. Check both choices of
  first inverse axis separately. Compute the sharp linear maximum
  and attain it by a signed patch. Predict at least one layer
  will allow the stateless alternative for every output. Also
  check whether the stronger control removes the need on all
  five layers. If so withdraw the layer-level need for state.
  A failed sufficient condition alone is not a necessity result.

## Port and lifetime boundary

Proposed integer mode, 256 input bytes and 128 × 32 result bits
per tick. Compare one 256-term sum with two 128-term sums.
Use a 64 MiB source, 2 MiB total matrix argument store and
2 MiB result store, each with explicitly partitioned ports.
Charge cold transformed weights from the source, then local
reloads into alternating 32 KiB contexts. Use groups of 256
independent patches, duplicated halo, double-buffered activation
and result panels. Include a 512 by 256 byte ring with one read
per column per tick, independent source and sink, two separate
input transform stages, pair arithmetic, inverse and delivery.
Specify their widths, latency, tile scratch and read/write order.
Prepacked spatial weights and already quantized activations are
the starting point. Do not assign zero cost to scale discovery
by calling this a floating-point path.

Predict a sustained period of 2048 ticks with independent ports
and gapless weight switching, including a fixed nonzero pipeline
delay. Check overlapping lifetimes and simultaneous requests
for at least four groups, including the last drain. Require an
actual conflict when read and write of the ring are serialized
or when the delivery stream shares the fully occupied input
port. Those versions need at least sixteen and twelve ticks per
patch respectively at the specified traffic. Test a producer
or inverse stage reduced to one vector operation a tick and
a single weight context. A resource violation withdraws that
schedule even if the arithmetic is correct.

The reference comparison includes packed direct and one-axis
products, the eleven-issue ordinary construction, odd reduction
and an early inverse. Separate lower bounds for arbitrary linear
programs on independent patches from comparisons to fixed
schedules. Check overlapping-pixel and larger-transform
counterexamples to extrapolating a tile result to a frame.
Report model ticks only. Equal service with another arithmetic
withdraws any performance claim specific to binary wrapping.
