# How many positions must change to improve a real convolution row?

[Independent census](../2026-12-27-pbqp-census/README.md) ·
[Pairwise heuristic](../2026-12-27-pbqp-challengers/README.md) ·
[Application guide](../2026-12-27-pbqp-applications/README.md)

## Result

A pairwise objective can require coordinated changes at more than
two sites. Out of 226 distinct integer objectives, the best result
from nine runs of two-site descent reached the minimum in 217. On
the remaining nine, the smallest strictly improving replacement
changed between **three and eight of the nine positions**.

This describes distances from the particular incumbents, not a
lower bound on operations required by every algorithm. A solver may
traverse equal or worse intermediate assignments. The unit is a
choice for one 64-coefficient spatial position of one output channel.

## All nine exceptions

The census includes one fixed output channel per layer from each
of four fitting trajectories. Deduplicate identical integer tables
before counting. The first occurrence identifies the source. Layer,
row and label indices start at zero. Sites follow the row-major order
of the 3 × 3 kernel. Better counts complete label vectors that strictly
beat the pair solution. Some may encode the same coefficients.

| Model | Trajectory | Layer | Row | Minimum changes | Better | Table digest prefix |
|---|---|---:|---:|---:|---:|---|
| TAESD3 | intact | 12 | 20 | 6 | 45 | cb880b0e |
| TAESD3 | descent | 7 | 33 | 5 | 10 | 63d77d54 |
| TAESD3 | exact | 17 | 7 | 3 | 666 | 47b8a624 |
| TAEF1 | intact | 4 | 28 | 5 | 76 | 59f539f9 |
| TAEF1 | descent | 11 | 61 | 7 | 1 | c7b006b5 |
| TAEF1 | descent | 25 | 63 | 4 | 1 | 75d07da0 |
| TAEF1 | exact | 18 | 30 | 7 | 2 | 81ac1b2f |
| TAEF1 | residual | 14 | 2 | 7 | 191 | 52b74272 |
| TAEF1 | residual | 18 | 30 | 8 | 3 | 2dd71081 |

## Two cases at the ends of the observed range

**Three changes, TAESD3.** Start from `033002201`. The unique
improvement at distance three is `038008211`, replacing labels
at sites 2, 5 and 7. Call these moves A, B and C. Define each vertex
cost as the full objective change of just that move. Define an edge
cost as the joint change of two moves minus both individual changes.
Since the objective is pairwise, the sum of all active vertices and
their induced edges is exact in this restricted binary problem.

| Active changes | Change in integer cost |
|---|---:|
| A | +553,007,708 |
| B | +734,433,597 |
| C | +662,587,170 |
| A and B | +347,958,203 |
| A and C | +987,425,332 |
| B and C | +505,114,360 |
| A, B and C | −109,530,580 |

The three edge corrections are −939,483,102, −228,169,546 and
−891,906,407 in AB, AC and BC order. All costs use the integer
units of the original tables (one unit represents 10⁻¹² of local
loss). This is the closest improvement, not the global optimum.

**Eight changes, TAEF1.** Start from `444445444`. Of the 387,420,489
assignments only three improve on this result. All three are at
distance eight. The lowest-cost one with the prescribed tie order is
`506100400`. Its cost is −2,281,207 instead of −1,074,888. Site 6
keeps label 4. Costs measure changes from the fixed anchor and can be
negative even though the underlying squared loss is nonnegative.

## Verification

Run the same two-site search as in the paired writer study on all
archived tables. Check each label vector by direct summation. The
previous census gives the true minimum. For each distinct failure
inspect every assignment with the independent triple decomposition.
Rescore each strict improvement directly and bin it by Hamming
distance from the two-site incumbent. Break ties at the smallest
distance by cost and then by lexicographic label order. Verify the
minimum against the census and each displayed change against the
sum of all its one- and two-site terms. All comparisons use the
original integer entries. No model or image is needed.

[Workflow](https://github.com/Vokerlee/tensor-inference-experiments/blob/7a5e63a234bcc64fe4c543cf86bed9108e499d07/.github/workflows/pavt-distance.yml) ·
[Run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/52162188191) ·
[Driver](../../../scripts/pbqp_distance.py) ·
[TAESD3 vectors](taesd3/distances.json) · [TAEF1 vectors](taef1/distances.json).
