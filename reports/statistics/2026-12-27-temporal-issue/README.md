# Do paired temporal filters expose a movable issue?

[Fixed predictions](https://github.com/Vokerlee/tensor-inference-experiments/blob/660cd228293f8b8434354adcfa8885e273cb2672/data/temporal-issue-20261227/README.md) ·
[Compiler](../../../scripts/temporal_issues.py) · [Checker](../../../scripts/audit_temporal_issues.py) ·
[Counts](temporal-issue.json) ·
[CPU run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52042163155)

**Decision.** The two regimes are constructively attainable in exact
arithmetic. The [Wan capture](../2026-12-01-wan-temporal-controls/wan-real-video-capture-20261201/report.json.gz)
excludes the move in every tested spatial factorization at the
specified two-frame boundary. Stop this application to those calls.

## Arithmetic

Each of two outputs is a sum over three consecutive temporal
planes with the same arbitrary filter. An issue sums K products
into one result per output channel. Test C = 1 through 10,
K = 1 through 3C + 1 and one through four independent scale
replies. For each shape, solve the small transformation systems
over rational numbers. Expand all emitted terms in the original
filter and input coordinates. The checker uses only the tap
offset and the realized reply to specify the target. It requires
coefficient equality including zero coefficients on every foreign
reply. It checks the number of directions, the lane cap and the
absence of either unavailable plane in the common issue.

All 700 ordinary shape and reply cases passed. Of these, 105
three-issue and 16 four-issue cases admitted the common issue by
the fixed rule. All 218 selected replies passed. No search of
the infeasible programs is implied. The checker tests attainment
and the construction uses the predicted admission rule.

At each of K = 128 and 256, test five channel counts and four
reply counts, including the two-reply boundary floor(8K/11)
and its successor. At K = 256 and C = 96 the third reply fits,
the fourth does not. At C = 186 two fit, at 187 only one.
For all admitted boundary programs, reversing the first early
term changed a coefficient. Removing corrections for all foreign
replies also changed a coefficient whenever alternatives existed.

## Port check

The three entries in port_bounds are sufficient signed activation
bits, signed weight bits and the largest common output divisor
across issues. They bound the sums of absolute coefficients with
input magnitudes at most 7 and weight magnitudes at most 127.
They are specific to these emitted forms. The ordinary program
was checked for exactness and issue counts only.

The three-issue move uses five and nine bits with divisor one.
After inspecting this result, split the early weight sum between
two lanes, leaving one activation common. The same coefficient
checks then pass with five and eight bits, without a new issue.
The split always fits because the three-issue move requires
K ≥ 2C and uses at most C weight sums. The four-issue implementation
uses up to seven and ten bits with divisor two. This latter program
does not establish an eight-bit implementation.

## Application boundary

The [weight screen](../2026-11-30-wan22-temporal-weights/README.md)
alone cannot identify consecutive outputs. Of 100 recorded calls,
90 are dense unit-stride 3 × 3 × 3 convolutions and 38 produce a
pair. Only 19 contain two actual cached planes and at least two
new input planes for their first pair. All 19 have 256, 512 or
1024 input channels. The corresponding temporal sizes for zero,
one and two spatial transforms are 9C, 3C and C. None qualify
at either width even with a known scale. The C = 48 calls each
produce a single plane. The four separate 3 × 1 × 1 calls all
have 1024 input channels. Six pointwise calls complete the count.

These are calls from one archived decode. No full model evaluation,
measured latency or accuracy claim follows. Revisit for a changed
accumulation contract or a different graph boundary. Changing
the input video alone cannot fix this size obstruction.

## Reproduce

Use Python 3.12.16 with the standard library from the repository root.
Run `python -B scripts/audit_temporal_issues.py` and compare
`temporal-issue.json` with the archived file. The report includes
the compressed capture digest. The [workflow](../../../.github/workflows/temporal-issue.yml)
uses only that capture and the two scripts.
