# Does placement matter when scores and values use the same trained features?

Yes, for the selected additive GCResNet-50t operator. At fixed
input and output partitions the required communication differs
even when each site can use the full trained parameters and both
sides can perform arbitrary local computation. Three accuracy
contracts give different numerical conclusions.

[Prediction before the checkpoint](https://github.com/Vokerlee/tensor-inference-experiments/blob/12a860199448efef6a0db3603888cee94ba82463/data/global-context-cut-20261226/README.md) ·
[Certificate](certificate.json) · [Independent arithmetic](audit.json) ·
[Full domain extension](transfer.json) ·
[Earlier shared-input test](../2026-12-26-taesd-shared-input/README.md)

## Receiver and controls

The first attention module in the first bottleneck of stage zero
uses one 4096 × 64 input. Its spatial score and value are functions
of this same tensor. Compute softmax pooling, a projection to eight
channels, LayerNorm with epsilon 10^-6, ReLU, expansion to 64 and
residual addition at every token. Use exact real arithmetic with
the stored FP32 parameters. In the BF16 check round only the final
sum. This is a specified reference, not a tracing of the deployed
framework's intermediate floating point operations.

Split by the first and last 32 channels, or by the first and last
2048 tokens. Both sites know all weights and must output the same
portion of the answer as their input partition. Include every bit
of interaction, control, addresses and data-dependent timing.
No external replica or prior summary of the other site's input
is available. A line holds 2048 bits. Pack different independent
windows together, keeping the directions separate.

The graph and its geometry were known before the freeze. This is
a transfer to a different trained operator, with no inference about
the distribution of inputs from the rest of the model.

## Frozen smooth test

Both channel halves admit eight independent local coordinates:
the score and the seven differences of the reduction rows against
the eighth. The certificate gives pivot columns under rational
elimination. The two halves of the output projection each have
rank eight. At all ones the positive LayerNorm outputs are
0, 1, 3, 5, 6, 7 in zero-based indexing. All signs are strict,
all six active inputs are off the center and every gain is nonzero.

As error tends to zero, the coefficient of log2(1/error) for
channel placement is at least 8203 and at most 8204. For token
placement it is at most 15. The coefficient is not a finite count
of transfers. Here is the dimension accounting.

- At the common token, vary the score and centered projected value
  independently on each side. The two zero-sum score vectors each
  couple to value deviations on the opposite side through the
  derivative of softmax. This gives 2 × 4095 independent mixed
  directions for a scalar probe with a nonzero readout gradient.
- The seven mean directions survive the positive normalization
  floor. The six active coordinates are seen at both output sites.
  On their common one-dimensional derivative kernel the radial
  curvature of an off-center active coordinate is nonzero.
  This adds 7 + 6 to the mixed rank when probing both outputs.
- For a smooth phase, the nondegenerate mixed derivative estimate
  bounds the volume of every deterministic transcript rectangle
  by a constant times error to that rank. Local predictions can
  be subtracted separately on the two sides of the phase.
- Exchanging the two score-difference vectors and the two centered
  pooled contributions costs at most 2 × 4095 + 14 scalar
  descriptions at high accuracy. Whole-token partitions need
  just one eight-scalar message and one seven-scalar reply.

## Frozen exact BF16 test

Use the [specified directions](../../../data/global-context-cut-20261226/README.md)
and two independent binary signs per token. For balanced strings
let d be the distance and ρ = 1 − 2d/4096. If a and b are the
hyperbolic tangents of the half-score perturbations, the mean
coefficients of the two directions are

    (a + ρ b) / (1 + ρ ab)    and    (b + ρ a) / (1 + ρ ab).

The verifier uses exact rational reductions and 160 fractional
bits for outward-rounded intervals. Exponentials use a positive
Taylor series with a remainder bound, followed by repeated squaring.
Every endpoint interval rounds unambiguously to BF16. The direct
60-digit calculation evaluates the four token types and ordinary
exponentials. It agrees on the complete change mask for 229,504
comparisons. It shares the coefficient reader, not the pooling
formula or interval arithmetic.

At each of the 1793 even distances 512 through 4096 at least 121
of the 128 channel and local-sign cases change relative to distance
zero. A transcript containing two diagonal inputs also contains
their cross. Each site then has the same local input it had on
its own diagonal. Both signs occur on each side. The different
required answer is impossible on that transcript. Its diagonal
members must lie in one radius-511 Hamming ball.

For one window divide binomial(4096,2048) by the sum of
binomial(4096,j) for j from zero to 511. For a batch raise the
ratio to the batch size before taking the ceiling of its binary
logarithm. Every coordinate of a batch must pass the same test.
This gives 1872 bits for one window and 29,945 bits for 16.
The channel split therefore requires at least 15 lines for
16 windows. In the token split each site sends three 12-bit counts
of the four token types. The fourth count follows from the total.
This needs one line each way. Both bounds concern the same binary
family and the same exactly rounded output.

## Extension after the frozen checks

The count method does not handle arbitrary inputs. For all entries
in [0,2] use maximum absolute error on the **unrounded** output.
The distance witnesses now give a lower bound of 0.231666561 on
half the smallest separation in maximum norm. Hence the same
channel lower bound holds for every tolerance strictly below
that value. The following upper bound applies to the entire box.

Remove the common score at the all-ones input. For each half of
the tokens compute the log mean exponential mass and the weighted
mean of projected deviations from one, centered over the eight
projection rows. The log mass and each centered component are in
[−16,16] by row absolute sums. Send the log mass and the first
seven centered components to the other site. It combines the two
means by the sigmoid of the log-mass difference, then sends seven
coordinates of the global centered mean back. The constant
all-ones term and bias are public. The eighth coordinate is minus
the sum of the others.

Use W-bit uniform midpoint codes on [−16,16]. Each scalar error
is at most 16 × 2^−W. Recovering a missing coordinate twice costs
at most 14 such errors. The interpolating sigmoid has derivative
at most 1/4, so the mass error costs at most B/2 further units for
B the largest absolute centered row sum. LayerNorm contributes
at most 1000 in Euclidean norm before its gains. Use sqrt(8) < 3,
the largest absolute gain and the maximum absolute row sum of
the output projection. The resulting maximum output error is at
most 3,807,686 × 2^−W.

For W = 32, the token split therefore uses four lines over 16
windows at any tolerance from 3,807,686 × 2^−32 up to, but
excluding, 0.231666561. The channel split needs at least 15.
This is a nonempty interval of contracts, not an externally
chosen task tolerance. The result gives no exact BF16 promise
outside the binary family.

## Reproduction and limits

Use Python 3.12.16 with the standard library and assertions enabled
at [the tested revision](https://github.com/Vokerlee/tensor-inference-experiments/tree/2b5d9c22d9b168d23901aa62ce4a0d03a5ff598d).
The [workflow](../../../.github/workflows/gc-operator.yml)
uses bounded range reads. The [source helper](../../../scripts/global_context_source.py)
checks the mapping and records hashes for the eight FP32 fields.
All commands accept the same optional `--local` path to the
pinned safetensors file.

```sh
python -B scripts/check_global_context_cut.py --output certificate.json
python -B scripts/audit_global_context_cut.py --certificate certificate.json --output audit.json
python -B scripts/bound_global_context_transfer.py --certificate certificate.json --output transfer.json
```

[Interval check](../../../scripts/check_global_context_cut.py) ·
[Count audit](../../../scripts/audit_global_context_cut.py) ·
[Post-test bound](../../../scripts/bound_global_context_transfer.py)

If channel-sharded binary inputs have to be converted by a direct
swap, 2048 sign bits cross each way per window, or 32 lines over
the batch. A direct uncompressed swap of 32 BF16 channels at
2048 sites each way is much more expensive. A producer able to
write whole tokens can remove the need for conversion. This
supports a placement decision at production, with no speedup
claim. The model excludes local arithmetic service, traffic inside
each site, the rest of the bottleneck, image accuracy and energy.
