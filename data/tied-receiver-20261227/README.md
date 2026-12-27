# Which matrix differences survive a tied residual and rounding?

Use the [ten fixed filter banks](../../reports/statistics/2026-12-27-dense-operands/README.md)
and all previous activation limits. This is a new receiver on
the same coefficients. Neither source model is claimed to use
this receiver. Keep all 128 output channels and require identical
final codes for every bounded integer patch.

For each row g, take the input coordinate j at the center tap
and the matching channel. The receiver rounds
(g⋅x + 256 x[j] + bias)/256 to nearest with ties to even and
clips to [0,127]. Use integer bias from −128 through 128.
The residual branch is fixed. The competing convolution and
bias may be real affine maps. Test whether the final code
alone determines that affine map.

With D the activation peak and d=floor(D/2), predict every
row has d times its count of off-center unit coefficients
at least seven and d times its off-center absolute sum at
least 263. Here off-center means all coordinates other than
j, including other center channels. These conditions suffice
for three consecutive ties with a spanning set of tangent
patches. Audit the conditions on every filter and construct
actual adjacent ties, including both extreme biases. Preserve
failures. A failed sufficient condition is inconclusive.

Independently enumerate a small two-coordinate instance
to test uniqueness with the same parity of tie decisions.
Change the tie rule and test a nontrivial rescaling that
preserves the final outputs despite different preactivations.
Include a fractional bias and the difference between exact
code equality and tolerance of one code. No network quality,
speed or claim about the original graph.
